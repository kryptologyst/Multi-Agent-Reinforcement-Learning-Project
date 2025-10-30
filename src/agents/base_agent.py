"""
Base Agent Class for Multi-Agent Reinforcement Learning

Abstract base class defining the interface for all RL agents.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class AgentConfig:
    """Configuration for RL agents."""
    learning_rate: float = 3e-4
    batch_size: int = 64
    gamma: float = 0.99
    device: str = "auto"
    seed: Optional[int] = None


class BaseAgent(ABC):
    """
    Abstract base class for reinforcement learning agents.
    
    All agents must implement the core methods for acting, learning,
    and saving/loading models.
    """
    
    def __init__(self, config: AgentConfig, agent_id: int = 0):
        """
        Initialize the agent.
        
        Args:
            config: Agent configuration
            agent_id: Unique identifier for this agent
        """
        self.config = config
        self.agent_id = agent_id
        
        # Set device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
            
        # Set random seed
        if config.seed is not None:
            torch.manual_seed(config.seed)
            np.random.seed(config.seed)
            
        self.training = True
        
    @abstractmethod
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """
        Select an action given an observation.
        
        Args:
            observation: Current state observation
            deterministic: Whether to act deterministically
            
        Returns:
            Selected action
        """
        pass
        
    @abstractmethod
    def learn(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Update the agent's policy/value function.
        
        Args:
            batch: Batch of experience data
            
        Returns:
            Dictionary of training metrics
        """
        pass
        
    @abstractmethod
    def save(self, filepath: str) -> None:
        """
        Save the agent's model to file.
        
        Args:
            filepath: Path to save the model
        """
        pass
        
    @abstractmethod
    def load(self, filepath: str) -> None:
        """
        Load the agent's model from file.
        
        Args:
            filepath: Path to load the model from
        """
        pass
        
    def set_training(self, training: bool) -> None:
        """Set training mode."""
        self.training = training
        
    def get_action_space_size(self) -> int:
        """Get the size of the action space."""
        return 4  # Default for grid world (up, down, left, right)
        
    def get_observation_space_size(self) -> int:
        """Get the size of the observation space."""
        # This should be overridden by specific agents based on environment
        return 8  # Default for 2-agent grid world


class RandomAgent(BaseAgent):
    """Random agent for baseline comparison."""
    
    def __init__(self, config: AgentConfig, agent_id: int = 0):
        super().__init__(config, agent_id)
        self.action_space_size = self.get_action_space_size()
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Select a random action."""
        return np.random.randint(0, self.action_space_size)
        
    def learn(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """No learning for random agent."""
        return {"loss": 0.0}
        
    def save(self, filepath: str) -> None:
        """Save random agent (no-op)."""
        pass
        
    def load(self, filepath: str) -> None:
        """Load random agent (no-op)."""
        pass


class GreedyAgent(BaseAgent):
    """Greedy agent that moves towards the goal."""
    
    def __init__(self, config: AgentConfig, agent_id: int = 0):
        super().__init__(config, agent_id)
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """
        Select action to move towards goal.
        
        Args:
            observation: [agent_x, agent_y, goal_x, goal_y, ...]
            deterministic: Ignored for greedy agent
            
        Returns:
            Action to take (0=up, 1=down, 2=left, 3=right)
        """
        agent_x, agent_y = observation[0], observation[1]
        goal_x, goal_y = observation[2], observation[3]
        
        # Calculate direction to goal
        dx = goal_x - agent_x
        dy = goal_y - agent_y
        
        # Select action based on largest distance component
        if abs(dx) > abs(dy):
            return 3 if dx > 0 else 2  # Right or Left
        else:
            return 1 if dy > 0 else 0  # Down or Up
            
    def learn(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """No learning for greedy agent."""
        return {"loss": 0.0}
        
    def save(self, filepath: str) -> None:
        """Save greedy agent (no-op)."""
        pass
        
    def load(self, filepath: str) -> None:
        """Load greedy agent (no-op)."""
        pass
