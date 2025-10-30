"""
Logging utilities for multi-agent RL training.
"""

import logging
import os
from datetime import datetime
from typing import Dict, Any
import json


def setup_logger(experiment_name: str, log_level: str = "INFO") -> logging.Logger:
    """
    Set up logger for training experiments.
    
    Args:
        experiment_name: Name of the experiment
        log_level: Logging level
        
    Returns:
        Configured logger
    """
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(experiment_name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"logs/{experiment_name}_{timestamp}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


def log_metrics(logger: logging.Logger, metrics: Dict[str, Any], step: int) -> None:
    """
    Log training metrics.
    
    Args:
        logger: Logger instance
        metrics: Dictionary of metrics to log
        step: Current training step
    """
    metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    logger.info(f"Step {step}: {metrics_str}")


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """
    Save metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save the metrics
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
