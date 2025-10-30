"""
Training script for multi-agent reinforcement learning.

Supports training multiple agents with different algorithms in various environments.
"""

import argparse
import os
import yaml
import numpy as np
import torch
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from .envs import make_multi_agent_env
    from .agents import PPOAgent, DQNAgent, SACAgent, RandomAgent, GreedyAgent
    from .agents.base_agent import AgentConfig
    from .agents.ppo_agent import PPOConfig
    from .agents.dqn_agent import DQNConfig
    from .agents.sac_agent import SACConfig
    from .utils.logger import setup_logger, log_metrics
    from .utils.config import load_config, save_config
except ImportError:
    # Fallback for direct execution
    from envs import make_multi_agent_env
    from agents import PPOAgent, DQNAgent, SACAgent, RandomAgent, GreedyAgent
    from agents.base_agent import AgentConfig
    from agents.ppo_agent import PPOConfig
    from agents.dqn_agent import DQNConfig
    from agents.sac_agent import SACConfig
    from utils.logger import setup_logger, log_metrics
    from utils.config import load_config, save_config


class MultiAgentTrainer:
    """Trainer for multi-agent reinforcement learning."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = setup_logger(config.get("experiment_name", "marl_experiment"))
        
        # Create environment
        env_config = config["environment"]
        self.env = make_multi_agent_env(env_config["name"], **env_config.get("params", {}))
        
        # Create agents
        self.agents = self._create_agents(config["agents"])
        
        # Training parameters
        self.episodes = config["training"]["episodes"]
        self.max_steps = config["training"]["max_steps"]
        self.save_frequency = config["training"]["save_frequency"]
        self.eval_frequency = config["training"]["eval_frequency"]
        
        # Metrics tracking
        self.episode_rewards = {i: [] for i in range(self.env.n_agents)}
        self.episode_lengths = []
        self.training_metrics = {i: [] for i in range(self.env.n_agents)}
        
        # Create directories
        os.makedirs("logs", exist_ok=True)
        os.makedirs("checkpoints", exist_ok=True)
        
    def _create_agents(self, agent_configs: Dict[str, Any]) -> Dict[int, Any]:
        """Create agents based on configuration."""
        agents = {}
        
        for agent_id, config in agent_configs.items():
            agent_id = int(agent_id)
            algorithm = config["algorithm"]
            
            if algorithm == "ppo":
                agent_config = PPOConfig(**config.get("params", {}))
                agents[agent_id] = PPOAgent(agent_config, agent_id, self.env.observation_space.shape[0])
            elif algorithm == "dqn":
                agent_config = DQNConfig(**config.get("params", {}))
                agents[agent_id] = DQNAgent(agent_config, agent_id, self.env.observation_space.shape[0])
            elif algorithm == "sac":
                agent_config = SACConfig(**config.get("params", {}))
                agents[agent_id] = SACAgent(agent_config, agent_id, self.env.observation_space.shape[0])
            elif algorithm == "random":
                agent_config = AgentConfig(**config.get("params", {}))
                agents[agent_id] = RandomAgent(agent_config, agent_id)
            elif algorithm == "greedy":
                agent_config = AgentConfig(**config.get("params", {}))
                agents[agent_id] = GreedyAgent(agent_config, agent_id)
            else:
                raise ValueError(f"Unknown algorithm: {algorithm}")
                
        return agents
        
    def train(self) -> None:
        """Main training loop."""
        self.logger.info("Starting training...")
        
        for episode in tqdm(range(self.episodes), desc="Training"):
            episode_rewards, episode_length = self._run_episode()
            
            # Store metrics
            for agent_id, reward in episode_rewards.items():
                self.episode_rewards[agent_id].append(reward)
            self.episode_lengths.append(episode_length)
            
            # Log progress
            if episode % 10 == 0:
                avg_rewards = {agent_id: np.mean(rewards[-10:]) for agent_id, rewards in self.episode_rewards.items()}
                avg_length = np.mean(self.episode_lengths[-10:])
                
                self.logger.info(f"Episode {episode}: Avg Rewards = {avg_rewards}, Avg Length = {avg_length:.2f}")
                
            # Save checkpoints
            if episode % self.save_frequency == 0 and episode > 0:
                self._save_checkpoints(episode)
                
            # Evaluation
            if episode % self.eval_frequency == 0 and episode > 0:
                self._evaluate(episode)
                
        self.logger.info("Training completed!")
        self._save_final_results()
        
    def _run_episode(self) -> Tuple[Dict[int, float], int]:
        """Run a single episode."""
        observations, info = self.env.reset()
        episode_rewards = {i: 0.0 for i in range(self.env.n_agents)}
        
        for step in range(self.max_steps):
            # Get actions from all agents
            actions = {}
            for agent_id, obs in observations.items():
                actions[agent_id] = self.agents[agent_id].act(obs)
                
            # Step environment
            next_observations, rewards, terminated, truncated, info = self.env.step(actions)
            
            # Store transitions and learn
            for agent_id in range(self.env.n_agents):
                episode_rewards[agent_id] += rewards[agent_id]
                
                # Store transition for learning agents
                if hasattr(self.agents[agent_id], 'store_transition'):
                    self.agents[agent_id].store_transition(
                        observations[agent_id],
                        actions[agent_id],
                        rewards[agent_id],
                        next_observations[agent_id],
                        terminated[agent_id] or truncated[agent_id]
                    )
                    
            observations = next_observations
            
            # Check termination
            if any(terminated.values()) or any(truncated.values()):
                break
                
        # Learn from experience
        for agent_id, agent in self.agents.items():
            if hasattr(agent, 'learn'):
                metrics = agent.learn({})
                if metrics:
                    self.training_metrics[agent_id].append(metrics)
                    
        return episode_rewards, step + 1
        
    def _evaluate(self, episode: int) -> None:
        """Evaluate agents' performance."""
        self.logger.info(f"Evaluating at episode {episode}...")
        
        eval_episodes = 10
        eval_rewards = {i: [] for i in range(self.env.n_agents)}
        
        for _ in range(eval_episodes):
            observations, _ = self.env.reset()
            episode_rewards = {i: 0.0 for i in range(self.env.n_agents)}
            
            for step in range(self.max_steps):
                # Get deterministic actions for evaluation
                actions = {}
                for agent_id, obs in observations.items():
                    actions[agent_id] = self.agents[agent_id].act(obs, deterministic=True)
                    
                next_observations, rewards, terminated, truncated, _ = self.env.step(actions)
                
                for agent_id in range(self.env.n_agents):
                    episode_rewards[agent_id] += rewards[agent_id]
                    
                observations = next_observations
                
                if any(terminated.values()) or any(truncated.values()):
                    break
                    
            for agent_id, reward in episode_rewards.items():
                eval_rewards[agent_id].append(reward)
                
        # Log evaluation results
        avg_eval_rewards = {agent_id: np.mean(rewards) for agent_id, rewards in eval_rewards.items()}
        self.logger.info(f"Evaluation rewards: {avg_eval_rewards}")
        
    def _save_checkpoints(self, episode: int) -> None:
        """Save agent checkpoints."""
        for agent_id, agent in self.agents.items():
            if hasattr(agent, 'save'):
                checkpoint_path = f"checkpoints/agent_{agent_id}_episode_{episode}.pkl"
                agent.save(checkpoint_path)
                
    def _save_final_results(self) -> None:
        """Save final training results."""
        # Save training curves
        self._plot_training_curves()
        
        # Save final models
        for agent_id, agent in self.agents.items():
            if hasattr(agent, 'save'):
                final_path = f"checkpoints/agent_{agent_id}_final.pkl"
                agent.save(final_path)
                
        # Save metrics
        metrics_data = {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "training_metrics": self.training_metrics
        }
        
        import json
        with open("logs/training_metrics.json", "w") as f:
            json.dump(metrics_data, f, indent=2)
            
    def _plot_training_curves(self) -> None:
        """Plot training curves."""
        plt.figure(figsize=(15, 5))
        
        # Plot rewards
        plt.subplot(1, 3, 1)
        for agent_id, rewards in self.episode_rewards.items():
            plt.plot(rewards, label=f"Agent {agent_id}")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Episode Rewards")
        plt.legend()
        plt.grid(True)
        
        # Plot episode lengths
        plt.subplot(1, 3, 2)
        plt.plot(self.episode_lengths)
        plt.xlabel("Episode")
        plt.ylabel("Episode Length")
        plt.title("Episode Lengths")
        plt.grid(True)
        
        # Plot training metrics (loss)
        plt.subplot(1, 3, 3)
        for agent_id, metrics in self.training_metrics.items():
            if metrics and "loss" in metrics[0]:
                losses = [m["loss"] for m in metrics]
                plt.plot(losses, label=f"Agent {agent_id}")
        plt.xlabel("Training Step")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig("logs/training_curves.png", dpi=300, bbox_inches="tight")
        plt.close()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train multi-agent RL agents")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Config file path")
    parser.add_argument("--episodes", type=int, help="Number of training episodes")
    parser.add_argument("--env", type=str, help="Environment name")
    parser.add_argument("--agent1", type=str, help="Algorithm for agent 1")
    parser.add_argument("--agent2", type=str, help="Algorithm for agent 2")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.episodes:
        config["training"]["episodes"] = args.episodes
    if args.env:
        config["environment"]["name"] = args.env
    if args.agent1:
        config["agents"]["0"]["algorithm"] = args.agent1
    if args.agent2:
        config["agents"]["1"]["algorithm"] = args.agent2
        
    # Create trainer and start training
    trainer = MultiAgentTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
