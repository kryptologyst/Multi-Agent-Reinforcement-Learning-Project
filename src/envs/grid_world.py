"""
Multi-Agent Grid World Environment

A gymnasium-compatible environment for multi-agent reinforcement learning
with competitive and cooperative scenarios.
"""

from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class AgentState:
    """Represents the state of a single agent."""
    position: Tuple[int, int]
    reached_goal: bool = False
    steps_taken: int = 0


class MultiAgentGridEnv(gym.Env):
    """
    Multi-Agent Grid World Environment.
    
    Supports both competitive and cooperative scenarios with configurable
    grid size, number of agents, and reward structures.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        size: int = 5,
        n_agents: int = 2,
        goal_positions: Optional[List[Tuple[int, int]]] = None,
        mode: str = "competitive",  # "competitive" or "cooperative"
        max_steps: int = 100,
        render_mode: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the multi-agent grid environment.
        
        Args:
            size: Grid size (size x size)
            n_agents: Number of agents
            goal_positions: List of goal positions for each agent
            mode: "competitive" (first to goal wins) or "cooperative" (all must reach goals)
            max_steps: Maximum steps per episode
            render_mode: Rendering mode ("human" or "rgb_array")
        """
        super().__init__()
        
        self.size = size
        self.n_agents = n_agents
        self.mode = mode
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Set goal positions
        if goal_positions is None:
            if mode == "competitive":
                # Single goal for competition
                self.goal_positions = [(size - 1, size - 1)] * n_agents
            else:
                # Different goals for cooperation
                self.goal_positions = [
                    (size - 1, size - 1),
                    (size - 1, 0),
                    (0, size - 1),
                    (0, 0)
                ][:n_agents]
        else:
            self.goal_positions = goal_positions
            
        # Action space: 4 directions (up, down, left, right)
        self.action_space = spaces.Discrete(4)
        
        # Observation space: agent position + goal position + other agents' positions
        obs_dim = 2 + 2 + 2 * (n_agents - 1)  # pos + goal + other agents
        self.observation_space = spaces.Box(
            low=0, high=size-1, shape=(obs_dim,), dtype=np.int32
        )
        
        # Initialize state
        self.agents: List[AgentState] = []
        self.step_count = 0
        self._setup_initial_positions()
        
    def _setup_initial_positions(self) -> None:
        """Set up initial agent positions."""
        self.agents = []
        
        # Place agents at different corners/edges
        initial_positions = [
            (0, 0),  # Top-left
            (0, self.size - 1),  # Top-right
            (self.size - 1, 0),  # Bottom-left
            (self.size - 1, self.size - 1)  # Bottom-right
        ]
        
        for i in range(self.n_agents):
            pos = initial_positions[i % len(initial_positions)]
            self.agents.append(AgentState(position=pos))
            
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)
        
        self.step_count = 0
        self._setup_initial_positions()
        
        observations = self._get_observations()
        info = self._get_info()
        
        return observations, info
        
    def step(
        self, 
        actions: Dict[int, int]
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, bool], Dict[int, bool], Dict[str, Any]]:
        """Execute one step in the environment."""
        self.step_count += 1
        
        # Move agents
        for agent_id, action in actions.items():
            if agent_id < len(self.agents) and not self.agents[agent_id].reached_goal:
                self._move_agent(agent_id, action)
                
        # Calculate rewards
        rewards = self._calculate_rewards()
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = {i: self.step_count >= self.max_steps for i in range(self.n_agents)}
        
        # Get observations and info
        observations = self._get_observations()
        info = self._get_info()
        
        return observations, rewards, terminated, truncated, info
        
    def _move_agent(self, agent_id: int, action: int) -> None:
        """Move an agent according to the action."""
        agent = self.agents[agent_id]
        
        # Action mapping: 0=up, 1=down, 2=left, 3=right
        action_map = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        dr, dc = action_map[action]
        new_r = np.clip(agent.position[0] + dr, 0, self.size - 1)
        new_c = np.clip(agent.position[1] + dc, 0, self.size - 1)
        
        agent.position = (new_r, new_c)
        agent.steps_taken += 1
        
        # Check if agent reached its goal
        if agent.position == self.goal_positions[agent_id]:
            agent.reached_goal = True
            
    def _calculate_rewards(self) -> Dict[int, float]:
        """Calculate rewards for all agents."""
        rewards = {}
        
        for i, agent in enumerate(self.agents):
            if agent.reached_goal:
                if self.mode == "competitive":
                    # Competitive: only first agent gets reward
                    if not any(other.reached_goal for j, other in enumerate(self.agents) if j != i):
                        rewards[i] = 10.0  # Win reward
                    else:
                        rewards[i] = 0.0  # Lost
                else:
                    # Cooperative: all agents get reward for reaching goals
                    rewards[i] = 10.0
            else:
                # Distance-based reward to encourage progress
                goal_pos = self.goal_positions[i]
                distance = abs(agent.position[0] - goal_pos[0]) + abs(agent.position[1] - goal_pos[1])
                max_distance = 2 * (self.size - 1)
                rewards[i] = -distance / max_distance  # Negative reward for distance
                
        return rewards
        
    def _check_termination(self) -> Dict[int, bool]:
        """Check if the episode should terminate."""
        terminated = {}
        
        if self.mode == "competitive":
            # Competitive: episode ends when any agent reaches goal
            any_reached = any(agent.reached_goal for agent in self.agents)
            for i in range(self.n_agents):
                terminated[i] = any_reached
        else:
            # Cooperative: episode ends when all agents reach their goals
            all_reached = all(agent.reached_goal for agent in self.agents)
            for i in range(self.n_agents):
                terminated[i] = all_reached
                
        return terminated
        
    def _get_observations(self) -> Dict[int, np.ndarray]:
        """Get observations for all agents."""
        observations = {}
        
        for i, agent in enumerate(self.agents):
            obs = []
            
            # Agent's own position
            obs.extend(agent.position)
            
            # Goal position
            obs.extend(self.goal_positions[i])
            
            # Other agents' positions
            for j, other_agent in enumerate(self.agents):
                if j != i:
                    obs.extend(other_agent.position)
                    
            observations[i] = np.array(obs, dtype=np.int32)
            
        return observations
        
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the environment state."""
        return {
            "step_count": self.step_count,
            "agents_reached_goal": [agent.reached_goal for agent in self.agents],
            "agent_positions": [agent.position for agent in self.agents],
            "goal_positions": self.goal_positions
        }
        
    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        elif self.render_mode == "human":
            self._render_human()
            return None
            
    def _render_rgb_array(self) -> np.ndarray:
        """Render environment as RGB array."""
        # Create RGB grid
        grid = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        
        # Mark goals
        for i, goal_pos in enumerate(self.goal_positions):
            r, c = goal_pos
            grid[r, c] = [255, 255, 0]  # Yellow for goals
            
        # Mark agents
        colors = [
            [255, 0, 0],    # Red
            [0, 255, 0],    # Green
            [0, 0, 255],    # Blue
            [255, 0, 255],  # Magenta
        ]
        
        for i, agent in enumerate(self.agents):
            r, c = agent.position
            color = colors[i % len(colors)]
            grid[r, c] = color
            
        return grid
        
    def _render_human(self) -> None:
        """Render environment for human viewing."""
        rgb_array = self._render_rgb_array()
        
        plt.figure(figsize=(6, 6))
        plt.imshow(rgb_array)
        plt.title(f"Multi-Agent Grid World (Step {self.step_count})")
        plt.xticks(range(self.size))
        plt.yticks(range(self.size))
        plt.grid(True, alpha=0.3)
        plt.show()
        
    def close(self) -> None:
        """Clean up resources."""
        plt.close('all')


# Convenience function to create environments
def make_multi_agent_env(
    env_name: str = "grid_race",
    **kwargs
) -> MultiAgentGridEnv:
    """
    Create a multi-agent environment.
    
    Args:
        env_name: Name of the environment preset
        **kwargs: Additional arguments passed to MultiAgentGridEnv
        
    Returns:
        Configured MultiAgentGridEnv instance
    """
    presets = {
        "grid_race": {
            "size": 5,
            "n_agents": 2,
            "mode": "competitive",
            "max_steps": 50
        },
        "cooperative_nav": {
            "size": 6,
            "n_agents": 3,
            "mode": "cooperative",
            "max_steps": 100
        },
        "large_competitive": {
            "size": 8,
            "n_agents": 4,
            "mode": "competitive",
            "max_steps": 150
        }
    }
    
    if env_name in presets:
        config = presets[env_name].copy()
        config.update(kwargs)
        return MultiAgentGridEnv(**config)
    else:
        raise ValueError(f"Unknown environment preset: {env_name}")


if __name__ == "__main__":
    # Demo the environment
    env = make_multi_agent_env("grid_race", render_mode="human")
    
    obs, info = env.reset()
    print("Initial observations:", obs)
    
    for step in range(10):
        # Random actions for demo
        actions = {i: env.action_space.sample() for i in range(env.n_agents)}
        
        obs, rewards, terminated, truncated, info = env.step(actions)
        
        print(f"Step {step}: Rewards = {rewards}")
        
        if any(terminated.values()) or any(truncated.values()):
            break
            
    env.close()
