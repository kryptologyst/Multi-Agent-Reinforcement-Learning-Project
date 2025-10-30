"""
Deep Q-Network (DQN) Agent Implementation

Implements DQN with experience replay, target network, and epsilon-greedy exploration.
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


class DQNNetwork(nn.Module):
    """Deep Q-Network architecture."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(obs)


@dataclass
class DQNConfig(AgentConfig):
    """Configuration for DQN agent."""
    learning_rate: float = 1e-3
    batch_size: int = 64
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    target_update_freq: int = 100
    buffer_size: int = 10000
    device: str = "auto"
    seed: Optional[int] = None


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent with experience replay and target network.
    
    Implements DQN with epsilon-greedy exploration, experience replay buffer,
    and periodic target network updates.
    """
    
    def __init__(self, config: DQNConfig, agent_id: int = 0, obs_dim: int = 8):
        super().__init__(config, agent_id)
        
        self.obs_dim = obs_dim
        self.action_dim = self.get_action_space_size()
        
        # Initialize networks
        self.q_network = DQNNetwork(obs_dim, self.action_dim).to(self.device)
        self.target_network = DQNNetwork(obs_dim, self.action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=config.learning_rate)
        
        # Experience replay buffer
        self.buffer = ReplayBuffer(config.buffer_size)
        
        # Exploration parameters
        self.epsilon = config.epsilon_start
        self.epsilon_end = config.epsilon_end
        self.epsilon_decay = config.epsilon_decay
        
        # Training parameters
        self.target_update_freq = config.target_update_freq
        self.update_count = 0
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Select action using epsilon-greedy policy."""
        if not deterministic and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
            
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(obs_tensor)
            action = torch.argmax(q_values, dim=-1).item()
            
        return action
        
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
        """Update the Q-network using experience replay."""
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
        
        # Current Q-values
        current_q_values = self.q_network(obs).gather(1, actions.unsqueeze(1))
        
        # Next Q-values from target network
        with torch.no_grad():
            next_q_values = self.target_network(next_obs).max(1)[0]
            target_q_values = rewards + (self.config.gamma * next_q_values * ~dones)
            
        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
            
        # Decay epsilon
        if self.epsilon > self.epsilon_end:
            self.epsilon *= self.epsilon_decay
            
        return {"loss": loss.item(), "epsilon": self.epsilon}
        
    def save(self, filepath: str) -> None:
        """Save the agent's model."""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'config': self.config
        }, filepath)
        
    def load(self, filepath: str) -> None:
        """Load the agent's model."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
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
