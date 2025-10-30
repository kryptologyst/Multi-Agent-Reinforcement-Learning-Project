"""
Unit tests for multi-agent RL components.
"""

import pytest
import numpy as np
import torch
from src.envs import MultiAgentGridEnv, make_multi_agent_env
from src.agents import PPOAgent, DQNAgent, SACAgent, RandomAgent, GreedyAgent
from src.agents.base_agent import PPOConfig, DQNConfig, SACConfig, AgentConfig


class TestMultiAgentGridEnv:
    """Test cases for MultiAgentGridEnv."""
    
    def test_environment_initialization(self):
        """Test environment initialization."""
        env = MultiAgentGridEnv(size=5, n_agents=2)
        
        assert env.size == 5
        assert env.n_agents == 2
        assert env.action_space.n == 4
        assert env.observation_space.shape[0] == 6  # 2 + 2 + 2
        
    def test_reset(self):
        """Test environment reset."""
        env = MultiAgentGridEnv(size=5, n_agents=2)
        observations, info = env.reset()
        
        assert len(observations) == 2
        assert all(isinstance(obs, np.ndarray) for obs in observations.values())
        assert all(len(obs) == 6 for obs in observations.values())
        
    def test_step(self):
        """Test environment step."""
        env = MultiAgentGridEnv(size=5, n_agents=2)
        observations, _ = env.reset()
        
        actions = {0: 0, 1: 1}  # Up and down
        next_observations, rewards, terminated, truncated, info = env.step(actions)
        
        assert len(rewards) == 2
        assert len(terminated) == 2
        assert len(truncated) == 2
        assert all(isinstance(r, float) for r in rewards.values())
        assert all(isinstance(t, bool) for t in terminated.values())
        
    def test_goal_reaching(self):
        """Test goal reaching behavior."""
        env = MultiAgentGridEnv(size=3, n_agents=1, goal_positions=[(2, 2)])
        observations, _ = env.reset()
        
        # Move agent to goal
        for _ in range(10):
            actions = {0: 1}  # Down
            observations, rewards, terminated, truncated, info = env.step(actions)
            
            if any(terminated.values()):
                assert rewards[0] > 0  # Should get positive reward
                break
                
    def test_competitive_mode(self):
        """Test competitive mode."""
        env = MultiAgentGridEnv(size=3, n_agents=2, mode="competitive")
        observations, _ = env.reset()
        
        # First agent reaches goal
        actions = {0: 1, 1: 0}  # Agent 0 down, Agent 1 up
        observations, rewards, terminated, truncated, info = env.step(actions)
        
        # Both agents should be terminated in competitive mode
        assert all(terminated.values())


class TestAgents:
    """Test cases for RL agents."""
    
    def test_random_agent(self):
        """Test random agent."""
        config = AgentConfig()
        agent = RandomAgent(config, agent_id=0)
        
        obs = np.array([0, 0, 4, 4, 0, 4])  # Sample observation
        action = agent.act(obs)
        
        assert 0 <= action < 4
        assert isinstance(action, int)
        
    def test_greedy_agent(self):
        """Test greedy agent."""
        config = AgentConfig()
        agent = GreedyAgent(config, agent_id=0)
        
        # Agent at (0,0), goal at (4,4)
        obs = np.array([0, 0, 4, 4, 0, 4])
        action = agent.act(obs)
        
        # Should move towards goal (right or down)
        assert action in [1, 3]  # Down or Right
        
    def test_ppo_agent(self):
        """Test PPO agent."""
        config = PPOConfig()
        agent = PPOAgent(config, agent_id=0, obs_dim=6)
        
        obs = np.array([0, 0, 4, 4, 0, 4])
        action = agent.act(obs)
        
        assert 0 <= action < 4
        assert isinstance(action, int)
        
        # Test learning
        metrics = agent.learn({})
        assert isinstance(metrics, dict)
        
    def test_dqn_agent(self):
        """Test DQN agent."""
        config = DQNConfig()
        agent = DQNAgent(config, agent_id=0, obs_dim=6)
        
        obs = np.array([0, 0, 4, 4, 0, 4])
        action = agent.act(obs)
        
        assert 0 <= action < 4
        assert isinstance(action, int)
        
        # Test learning
        metrics = agent.learn({})
        assert isinstance(metrics, dict)


class TestEnvironmentPresets:
    """Test cases for environment presets."""
    
    def test_grid_race_preset(self):
        """Test grid race preset."""
        env = make_multi_agent_env("grid_race")
        
        assert env.size == 5
        assert env.n_agents == 2
        assert env.mode == "competitive"
        
    def test_cooperative_nav_preset(self):
        """Test cooperative navigation preset."""
        env = make_multi_agent_env("cooperative_nav")
        
        assert env.size == 6
        assert env.n_agents == 3
        assert env.mode == "cooperative"
        
    def test_invalid_preset(self):
        """Test invalid preset raises error."""
        with pytest.raises(ValueError):
            make_multi_agent_env("invalid_preset")


if __name__ == "__main__":
    pytest.main([__file__])
