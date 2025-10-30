#!/usr/bin/env python3
"""
Simple demo script for multi-agent RL framework.
"""

import sys
import os
sys.path.append('src')

from envs import make_multi_agent_env
from agents import RandomAgent, GreedyAgent
from agents.base_agent import AgentConfig


def main():
    """Run a simple demo."""
    print("Multi-Agent RL Framework Demo")
    print("=" * 40)
    
    # Create environment
    env = make_multi_agent_env("grid_race")
    print(f"Environment: {env.size}x{env.size} grid with {env.n_agents} agents")
    
    # Create agents
    random_agent = RandomAgent(AgentConfig(), agent_id=0)
    greedy_agent = GreedyAgent(AgentConfig(), agent_id=1)
    
    print(f"Created agents: Random vs Greedy")
    
    # Run episodes
    for episode in range(3):
        print(f"\nEpisode {episode + 1}:")
        
        observations, info = env.reset()
        total_rewards = {0: 0.0, 1: 0.0}
        
        print(f"  Initial positions: {info['agent_positions']}")
        
        for step in range(env.max_steps):
            # Get actions
            obs_0 = observations[0]
            obs_1 = observations[1]
            
            action_0 = random_agent.act(obs_0)
            action_1 = greedy_agent.act(obs_1)
            
            actions = {0: action_0, 1: action_1}
            
            # Step environment
            next_observations, rewards, terminated, truncated, info = env.step(actions)
            
            # Update rewards
            total_rewards[0] += rewards[0]
            total_rewards[1] += rewards[1]
            
            observations = next_observations
            
            # Check termination
            if any(terminated.values()) or any(truncated.values()):
                print(f"  Episode ended at step {step + 1}")
                print(f"  Final rewards: {total_rewards}")
                print(f"  Agents reached goal: {info['agents_reached_goal']}")
                break
        else:
            print(f"  Episode completed in {env.max_steps} steps")
            print(f"  Final rewards: {total_rewards}")
    
    env.close()
    print("\nDemo completed!")


if __name__ == "__main__":
    main()
