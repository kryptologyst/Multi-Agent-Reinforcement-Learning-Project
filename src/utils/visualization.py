"""
Visualization utilities for multi-agent RL.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Any, Optional
import os


def plot_training_curves(
    episode_rewards: Dict[int, List[float]],
    episode_lengths: List[float],
    training_metrics: Dict[int, List[Dict[str, float]]],
    save_path: Optional[str] = None
) -> None:
    """
    Plot training curves for multi-agent RL.
    
    Args:
        episode_rewards: Dictionary mapping agent IDs to reward lists
        episode_lengths: List of episode lengths
        training_metrics: Dictionary mapping agent IDs to training metrics
        save_path: Path to save the plot
    """
    plt.figure(figsize=(15, 5))
    
    # Plot rewards
    plt.subplot(1, 3, 1)
    for agent_id, rewards in episode_rewards.items():
        # Smooth the curve
        if len(rewards) > 10:
            smoothed = np.convolve(rewards, np.ones(10)/10, mode='valid')
            plt.plot(smoothed, label=f"Agent {agent_id}")
        else:
            plt.plot(rewards, label=f"Agent {agent_id}")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Episode Rewards")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot episode lengths
    plt.subplot(1, 3, 2)
    if len(episode_lengths) > 10:
        smoothed_lengths = np.convolve(episode_lengths, np.ones(10)/10, mode='valid')
        plt.plot(smoothed_lengths)
    else:
        plt.plot(episode_lengths)
    plt.xlabel("Episode")
    plt.ylabel("Episode Length")
    plt.title("Episode Lengths")
    plt.grid(True, alpha=0.3)
    
    # Plot training metrics (loss)
    plt.subplot(1, 3, 3)
    for agent_id, metrics in training_metrics.items():
        if metrics and "loss" in metrics[0]:
            losses = [m["loss"] for m in metrics]
            plt.plot(losses, label=f"Agent {agent_id}")
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
        
    plt.close()


def visualize_policy(
    agent,
    env,
    grid_size: int = 5,
    save_path: Optional[str] = None
) -> None:
    """
    Visualize an agent's policy on the grid.
    
    Args:
        agent: Trained agent
        env: Environment
        grid_size: Size of the grid
        save_path: Path to save the visualization
    """
    # Create policy grid
    policy_grid = np.zeros((grid_size, grid_size))
    
    # Sample other agent positions
    other_positions = [(0, 0), (0, grid_size-1), (grid_size-1, 0), (grid_size-1, grid_size-1)]
    
    for i in range(grid_size):
        for j in range(grid_size):
            # Create observation for this position
            obs = np.array([i, j, grid_size-1, grid_size-1] + 
                          [pos[0] for pos in other_positions[:env.n_agents-1]] +
                          [pos[1] for pos in other_positions[:env.n_agents-1]])
            
            # Get action from agent
            action = agent.act(obs, deterministic=True)
            policy_grid[i, j] = action
    
    # Create visualization
    plt.figure(figsize=(8, 6))
    
    # Create action mapping for visualization
    action_map = {0: "↑", 1: "↓", 2: "←", 3: "→"}
    
    # Plot policy grid
    for i in range(grid_size):
        for j in range(grid_size):
            action = int(policy_grid[i, j])
            plt.text(j, i, action_map[action], ha='center', va='center', 
                    fontsize=16, fontweight='bold')
    
    plt.xlim(-0.5, grid_size-0.5)
    plt.ylim(-0.5, grid_size-0.5)
    plt.gca().invert_yaxis()  # Invert y-axis to match matrix indexing
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.title("Agent Policy Visualization")
    plt.grid(True, alpha=0.3)
    
    # Add goal marker
    plt.scatter(grid_size-1, grid_size-1, s=200, c='red', marker='*', 
               label='Goal', zorder=5)
    plt.legend()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
        
    plt.close()


def plot_agent_comparison(
    results: Dict[str, Dict[int, List[float]]],
    save_path: Optional[str] = None
) -> None:
    """
    Plot comparison of different agents.
    
    Args:
        results: Dictionary mapping agent names to reward lists
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    for agent_name, rewards in results.items():
        if len(rewards) > 10:
            smoothed = np.convolve(rewards, np.ones(10)/10, mode='valid')
            plt.plot(smoothed, label=agent_name, linewidth=2)
        else:
            plt.plot(rewards, label=agent_name, linewidth=2)
    
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.title("Agent Performance Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
        
    plt.close()


def create_heatmap(
    data: np.ndarray,
    title: str,
    xlabel: str = "X",
    ylabel: str = "Y",
    save_path: Optional[str] = None
) -> None:
    """
    Create a heatmap visualization.
    
    Args:
        data: 2D array to visualize
        title: Title of the plot
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(data, annot=True, fmt='.2f', cmap='viridis')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
        
    plt.close()
