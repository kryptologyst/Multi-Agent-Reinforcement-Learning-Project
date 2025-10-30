"""
Command-line interface for multi-agent RL training and evaluation.
"""

import click
import yaml
import os
from src.train import MultiAgentTrainer
from src.utils.config import load_config, create_default_config, save_config
from src.envs import make_multi_agent_env
from src.agents import PPOAgent, DQNAgent, SACAgent, RandomAgent, GreedyAgent
from src.agents.base_agent import PPOConfig, DQNConfig, SACConfig, AgentConfig
from src.utils.visualization import plot_training_curves, visualize_policy


@click.group()
def cli():
    """Multi-Agent Reinforcement Learning CLI."""
    pass


@cli.command()
@click.option("--config", default="config/default.yaml", help="Config file path")
@click.option("--episodes", type=int, help="Number of training episodes")
@click.option("--env", help="Environment name")
@click.option("--agent1", help="Algorithm for agent 1")
@click.option("--agent2", help="Algorithm for agent 2")
def train(config, episodes, env, agent1, agent2):
    """Train multi-agent RL agents."""
    # Load configuration
    config_dict = load_config(config)
    
    # Override config with command line arguments
    if episodes:
        config_dict["training"]["episodes"] = episodes
    if env:
        config_dict["environment"]["name"] = env
    if agent1:
        config_dict["agents"]["0"]["algorithm"] = agent1
    if agent2:
        config_dict["agents"]["1"]["algorithm"] = agent2
        
    # Create trainer and start training
    trainer = MultiAgentTrainer(config_dict)
    trainer.train()


@cli.command()
@click.option("--model-path", required=True, help="Path to saved model")
@click.option("--episodes", default=10, help="Number of evaluation episodes")
@click.option("--render", is_flag=True, help="Render the environment")
def evaluate(model_path, episodes, render):
    """Evaluate a trained agent."""
    # This would load a saved model and evaluate it
    click.echo(f"Evaluating model from {model_path}")
    click.echo(f"Running {episodes} episodes")
    if render:
        click.echo("Rendering enabled")


@cli.command()
@click.option("--config", default="config/default.yaml", help="Config file path")
def demo(config):
    """Run a quick demo of the environment."""
    config_dict = load_config(config)
    
    # Create environment
    env_config = config_dict["environment"]
    env = make_multi_agent_env(env_config["name"], **env_config.get("params", {}))
    
    click.echo(f"Running demo with {env.n_agents} agents in {env_config['name']} environment")
    
    # Run a few episodes with random actions
    for episode in range(3):
        observations, info = env.reset()
        total_rewards = {i: 0.0 for i in range(env.n_agents)}
        
        for step in range(env.max_steps):
            actions = {}
            for agent_id, obs in observations.items():
                actions[agent_id] = env.action_space.sample()
                
            next_observations, rewards, terminated, truncated, info = env.step(actions)
            
            for agent_id in range(env.n_agents):
                total_rewards[agent_id] += rewards[agent_id]
                
            observations = next_observations
            
            if any(terminated.values()) or any(truncated.values()):
                break
                
        click.echo(f"Episode {episode + 1}: Rewards = {total_rewards}, Steps = {step + 1}")
        
    env.close()


@cli.command()
@click.option("--config", default="config/default.yaml", help="Config file path")
def visualize(config):
    """Visualize training results."""
    config_dict = load_config(config)
    
    # Check if training results exist
    metrics_file = "logs/training_metrics.json"
    if not os.path.exists(metrics_file):
        click.echo("No training metrics found. Please train agents first.")
        return
        
    import json
    with open(metrics_file, "r") as f:
        metrics = json.load(f)
        
    # Plot training curves
    plot_training_curves(
        metrics["episode_rewards"],
        metrics["episode_lengths"],
        metrics["training_metrics"],
        save_path="logs/training_curves.png"
    )
    
    click.echo("Training curves saved to logs/training_curves.png")


@cli.command()
def init():
    """Initialize a new experiment configuration."""
    config = create_default_config()
    
    # Save default config
    save_config(config, "config/my_experiment.yaml")
    
    click.echo("Created default configuration at config/my_experiment.yaml")
    click.echo("Edit this file to customize your experiment, then run:")
    click.echo("  python -m src.train --config config/my_experiment.yaml")


if __name__ == "__main__":
    cli()
