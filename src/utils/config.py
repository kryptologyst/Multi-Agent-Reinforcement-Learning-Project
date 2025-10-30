"""
Configuration utilities for multi-agent RL.
"""

import yaml
import os
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def create_default_config() -> Dict[str, Any]:
    """
    Create default configuration for multi-agent RL.
    
    Returns:
        Default configuration dictionary
    """
    return {
        "experiment_name": "marl_experiment",
        "environment": {
            "name": "grid_race",
            "params": {
                "size": 5,
                "n_agents": 2,
                "mode": "competitive",
                "max_steps": 50
            }
        },
        "agents": {
            "0": {
                "algorithm": "ppo",
                "params": {
                    "learning_rate": 3e-4,
                    "batch_size": 64,
                    "gamma": 0.99,
                    "clip_ratio": 0.2,
                    "ppo_epochs": 4
                }
            },
            "1": {
                "algorithm": "dqn",
                "params": {
                    "learning_rate": 1e-3,
                    "batch_size": 64,
                    "gamma": 0.99,
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.01,
                    "epsilon_decay": 0.995
                }
            }
        },
        "training": {
            "episodes": 1000,
            "max_steps": 100,
            "save_frequency": 100,
            "eval_frequency": 50
        }
    }
