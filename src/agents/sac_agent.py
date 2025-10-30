"""
Soft Actor-Critic (SAC) Agent Implementation

Implements SAC for continuous action spaces with automatic entropy tuning.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import deque
from dataclasses import dataclass

from .base_agent import BaseAgent, AgentConfig


class ActorNetwork(nn.Module):
    """Actor network for SAC."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # mean and log_std
        )
        
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the actor network."""
        output = self.network(obs)
        mean, log_std = torch.chunk(output, 2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std


class CriticNetwork(nn.Module):
    """Critic network for SAC."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Forward pass through the critic network."""
        input_tensor = torch.cat([obs, action], dim=-1)
        return self.network(input_tensor)


@dataclass
class SACConfig(AgentConfig):
    """Configuration for SAC agent."""
    learning_rate: float = 3e-4
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.2
    automatic_entropy_tuning: bool = True
    buffer_size: int = 100000
    device: str = "auto"
    seed: Optional[int] = None


class SACAgent(BaseAgent):
    """
    Soft Actor-Critic agent for continuous action spaces.
    
    Note: This implementation is adapted for discrete action spaces
    by treating actions as continuous and then discretizing them.
    """
    
    def __init__(self, config: SACConfig, agent_id: int = 0, obs_dim: int = 8):
        super().__init__(config, agent_id)
        
        self.obs_dim = obs_dim
        self.action_dim = self.get_action_space_size()
        
        # Initialize networks
        self.actor = ActorNetwork(obs_dim, self.action_dim).to(self.device)
        self.critic1 = CriticNetwork(obs_dim, self.action_dim).to(self.device)
        self.critic2 = CriticNetwork(obs_dim, self.action_dim).to(self.device)
        
        # Target networks
        self.target_critic1 = CriticNetwork(obs_dim, self.action_dim).to(self.device)
        self.target_critic2 = CriticNetwork(obs_dim, self.action_dim).to(self.device)
        
        # Copy parameters to target networks
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=config.learning_rate)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=config.learning_rate)
        
        # Experience replay buffer
        self.buffer = ReplayBuffer(config.buffer_size)
        
        # Entropy coefficient
        self.alpha = config.alpha
        self.automatic_entropy_tuning = config.automatic_entropy_tuning
        
        if self.automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor([self.action_dim]).to(self.device)).item()
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
            
        self.tau = config.tau
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Select action using current policy."""
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            mean, log_std = self.actor(obs_tensor)
            
            if deterministic:
                # Use mean for deterministic action
                action_continuous = torch.tanh(mean)
            else:
                # Sample from policy
                std = torch.exp(log_std)
                normal = torch.distributions.Normal(mean, std)
                x_t = normal.rsample()
                action_continuous = torch.tanh(x_t)
                
        # Convert continuous action to discrete
        action_discrete = self._continuous_to_discrete(action_continuous)
        return action_discrete
        
    def _continuous_to_discrete(self, action_continuous: torch.Tensor) -> int:
        """Convert continuous action to discrete action."""
        # Map continuous action [-1, 1] to discrete action [0, action_dim-1]
        action_scaled = (action_continuous + 1) / 2  # [0, 1]
        action_scaled = action_scaled * (self.action_dim - 1)  # [0, action_dim-1]
        return torch.round(action_scaled).clamp(0, self.action_dim - 1).int().item()
        
    def store_transition(
        self, 
        obs: np.ndarray, 
        action: int, 
        reward: float, 
        next_obs: np.ndarray, 
        done: bool
    ) -> None:
        """Store a transition in the replay buffer."""
        self.buffer.store(obs, action, reward, next_obs, done)
        
    def learn(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Update the SAC networks."""
        if len(self.buffer) < self.config.batch_size:
            return {"loss": 0.0}
            
        # Sample batch from replay buffer
        batch_data = self.buffer.sample(self.config.batch_size)
        obs, actions, rewards, next_obs, dones = batch_data
        
        # Convert to tensors
        obs = torch.FloatTensor(obs).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_obs = torch.FloatTensor(next_obs).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Convert discrete actions to continuous for SAC
        actions_continuous = self._discrete_to_continuous(actions)
        
        # Update critics
        with torch.no_grad():
            next_mean, next_log_std = self.actor(next_obs)
            next_std = torch.exp(next_log_std)
            next_normal = torch.distributions.Normal(next_mean, next_std)
            next_x_t = next_normal.rsample()
            next_actions = torch.tanh(next_x_t)
            
            target_q1 = self.target_critic1(next_obs, next_actions)
            target_q2 = self.target_critic2(next_obs, next_actions)
            target_q = torch.min(target_q1, target_q2)
            
            # Add entropy bonus
            log_prob = next_normal.log_prob(next_x_t)
            log_prob -= torch.log(1 - next_actions.pow(2) + 1e-6)
            log_prob = log_prob.sum(-1, keepdim=True)
            
            target_q = rewards.unsqueeze(1) + self.config.gamma * (1 - dones.unsqueeze(1)) * (target_q - self.alpha * log_prob)
            
        current_q1 = self.critic1(obs, actions_continuous)
        current_q2 = self.critic2(obs, actions_continuous)
        
        critic1_loss = F.mse_loss(current_q1, target_q)
        critic2_loss = F.mse_loss(current_q2, target_q)
        
        # Update critics
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Update actor
        mean, log_std = self.actor(obs)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        actions_sample = torch.tanh(x_t)
        
        q1 = self.critic1(obs, actions_sample)
        q2 = self.critic2(obs, actions_sample)
        q = torch.min(q1, q2)
        
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - actions_sample.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        
        actor_loss = (self.alpha * log_prob - q).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update entropy coefficient
        alpha_loss = 0.0
        if self.automatic_entropy_tuning:
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp()
            
        # Update target networks
        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)
        
        return {
            "actor_loss": actor_loss.item(),
            "critic1_loss": critic1_loss.item(),
            "critic2_loss": critic2_loss.item(),
            "alpha_loss": alpha_loss,
            "alpha": self.alpha.item() if isinstance(self.alpha, torch.Tensor) else self.alpha
        }
        
    def _discrete_to_continuous(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert discrete actions to continuous for SAC."""
        # Map discrete action [0, action_dim-1] to continuous action [-1, 1]
        actions_continuous = actions.float() / (self.action_dim - 1)  # [0, 1]
        actions_continuous = actions_continuous * 2 - 1  # [-1, 1]
        return actions_continuous.unsqueeze(-1)
        
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
            
    def save(self, filepath: str) -> None:
        """Save the agent's model."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic1_state_dict': self.critic1.state_dict(),
            'critic2_state_dict': self.critic2.state_dict(),
            'target_critic1_state_dict': self.target_critic1.state_dict(),
            'target_critic2_state_dict': self.target_critic2.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic1_optimizer_state_dict': self.critic1_optimizer.state_dict(),
            'critic2_optimizer_state_dict': self.critic2_optimizer.state_dict(),
            'alpha': self.alpha,
            'config': self.config
        }, filepath)
        
    def load(self, filepath: str) -> None:
        """Load the agent's model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic1.load_state_dict(checkpoint['critic1_state_dict'])
        self.critic2.load_state_dict(checkpoint['critic2_state_dict'])
        self.target_critic1.load_state_dict(checkpoint['target_critic1_state_dict'])
        self.target_critic2.load_state_dict(checkpoint['target_critic2_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic1_optimizer.load_state_dict(checkpoint['critic1_optimizer_state_dict'])
        self.critic2_optimizer.load_state_dict(checkpoint['critic2_optimizer_state_dict'])
        self.alpha = checkpoint['alpha']


class ReplayBuffer:
    """Experience replay buffer for SAC."""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        
    def store(
        self, 
        obs: np.ndarray, 
        action: int, 
        reward: float, 
        next_obs: np.ndarray, 
        done: bool
    ) -> None:
        """Store a transition."""
        self.buffer.append((obs, action, reward, next_obs, done))
        
    def sample(self, batch_size: int) -> Tuple[List, List, List, List, List]:
        """Sample a batch of transitions."""
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        return list(obs), list(actions), list(rewards), list(next_obs), list(dones)
        
    def __len__(self) -> int:
        return len(self.buffer)
