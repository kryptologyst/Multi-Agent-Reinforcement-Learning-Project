"""
Proximal Policy Optimization (PPO) Agent Implementation

Modern policy gradient algorithm with clipping for stable learning.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from collections import deque

from .base_agent import BaseAgent, AgentConfig
from dataclasses import dataclass


class PPONetwork(nn.Module):
    """Neural network for PPO agent."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the network."""
        shared_features = self.shared(obs)
        action_logits = self.actor(shared_features)
        value = self.critic(shared_features)
        return action_logits, value


@dataclass
class PPOConfig(AgentConfig):
    """Configuration for PPO agent."""
    learning_rate: float = 3e-4
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    device: str = "auto"
    seed: Optional[int] = None


class PPOAgent(BaseAgent):
    """
    Proximal Policy Optimization agent.
    
    Implements PPO with generalized advantage estimation (GAE)
    and experience replay buffer.
    """
    
    def __init__(self, config: PPOConfig, agent_id: int = 0, obs_dim: int = 8):
        super().__init__(config, agent_id)
        
        self.obs_dim = obs_dim
        self.action_dim = self.get_action_space_size()
        
        # Initialize network
        self.network = PPONetwork(obs_dim, self.action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.learning_rate)
        
        # Experience buffer
        self.buffer = PPOBuffer(config.gamma, config.gae_lambda)
        
        # Training parameters
        self.clip_ratio = config.clip_ratio
        self.value_loss_coef = config.value_loss_coef
        self.entropy_coef = config.entropy_coef
        self.max_grad_norm = config.max_grad_norm
        self.ppo_epochs = config.ppo_epochs
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Select action using current policy."""
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_logits, _ = self.network(obs_tensor)
            
            if deterministic:
                action = torch.argmax(action_logits, dim=-1).item()
            else:
                dist = Categorical(logits=action_logits)
                action = dist.sample().item()
                
        return action
        
    def store_transition(
        self, 
        obs: np.ndarray, 
        action: int, 
        reward: float, 
        next_obs: np.ndarray, 
        done: bool
    ) -> None:
        """Store a transition in the buffer."""
        with torch.no_grad():
            _, value = self.network(torch.FloatTensor(obs).unsqueeze(0).to(self.device))
            value = value.squeeze().item()
            
        self.buffer.store(obs, action, reward, value, done)
        
    def learn(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Update the policy using PPO."""
        if len(self.buffer) < self.config.batch_size:
            return {"loss": 0.0}
            
        # Get batch from buffer
        obs, actions, rewards, values, dones, advantages, returns = self.buffer.get()
        
        # Convert to tensors
        obs = torch.FloatTensor(obs).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        old_values = torch.FloatTensor(values).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0.0
        
        for _ in range(self.ppo_epochs):
            # Forward pass
            action_logits, new_values = self.network(obs)
            dist = Categorical(logits=action_logits)
            
            # Calculate policy loss
            log_probs = dist.log_prob(actions)
            old_log_probs = dist.log_prob(actions).detach()
            
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Calculate value loss
            value_loss = F.mse_loss(new_values.squeeze(), returns)
            
            # Calculate entropy loss
            entropy_loss = -dist.entropy().mean()
            
            # Total loss
            loss = policy_loss + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            
        # Clear buffer
        self.buffer.clear()
        
        return {
            "loss": total_loss / self.ppo_epochs,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item()
        }
        
    def save(self, filepath: str) -> None:
        """Save the agent's model."""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, filepath)
        
    def load(self, filepath: str) -> None:
        """Load the agent's model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


class PPOBuffer:
    """Experience buffer for PPO with GAE."""
    
    def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        
        self.observations = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        
    def store(
        self, 
        obs: np.ndarray, 
        action: int, 
        reward: float, 
        value: float, 
        done: bool
    ) -> None:
        """Store a transition."""
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        
    def get(self) -> Tuple[List, List, List, List, List, List, List]:
        """Get batch with computed advantages and returns."""
        obs = np.array(self.observations)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        values = np.array(self.values)
        dones = np.array(self.dones)
        
        # Compute advantages using GAE
        advantages = self._compute_gae(rewards, values, dones)
        returns = advantages + values
        
        return obs, actions, rewards, values, dones, advantages, returns
        
    def _compute_gae(
        self, 
        rewards: np.ndarray, 
        values: np.ndarray, 
        dones: np.ndarray
    ) -> np.ndarray:
        """Compute Generalized Advantage Estimation."""
        advantages = np.zeros_like(rewards)
        last_advantage = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
                
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_advantage = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
            
        return advantages
        
    def clear(self) -> None:
        """Clear the buffer."""
        self.observations.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        
    def __len__(self) -> int:
        return len(self.observations)
