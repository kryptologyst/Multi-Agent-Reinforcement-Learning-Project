# Multi-Agent Reinforcement Learning Project

A comprehensive multi-agent reinforcement learning framework featuring competitive and cooperative environments with state-of-the-art algorithms.

## Features

- **Modern RL Environment**: Gymnasium-compatible multi-agent grid world
- **Multiple Algorithms**: PPO, SAC, DQN, and Rainbow DQN implementations
- **Flexible Architecture**: Support for both discrete and continuous action spaces
- **Visualization**: Real-time training progress and policy visualization
- **Configuration**: YAML-based hyperparameter management
- **Logging**: TensorBoard and Weights & Biases integration
- **Testing**: Comprehensive unit test suite

## Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Multi-Agent-Reinforcement-Learning-Project.git
cd Multi-Agent-Reinforcement-Learning-Project
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Training Agents

Train two PPO agents in a competitive environment:
```bash
python -m src.train --env grid_race --agent1 ppo --agent2 ppo --episodes 1000
```

Train with custom configuration:
```bash
python -m src.train --config config/ppo_vs_dqn.yaml
```

### Visualization

View training progress:
```bash
python -m src.visualize --logdir logs/experiment_001
```

Interactive policy visualization:
```bash
python -m src.demo --model checkpoints/best_model.pkl
```

## Project Structure

```
├── src/
│   ├── agents/          # RL algorithm implementations
│   ├── envs/           # Environment definitions
│   ├── utils/          # Utility functions
│   └── train.py        # Training script
├── config/             # Configuration files
├── notebooks/          # Jupyter notebooks for analysis
├── tests/              # Unit tests
├── logs/               # Training logs
├── checkpoints/        # Model checkpoints
└── requirements.txt    # Dependencies
```

## Environments

### Grid Race
Two agents compete to reach a goal first in a 5x5 grid world.

### Cooperative Navigation
Multiple agents must cooperate to reach different goals while avoiding collisions.

### Custom Environments
Easily create new environments by extending the base `MultiAgentEnv` class.

## Algorithms

- **PPO**: Proximal Policy Optimization for both discrete and continuous actions
- **SAC**: Soft Actor-Critic for continuous action spaces
- **DQN**: Deep Q-Network with experience replay
- **Rainbow DQN**: Advanced DQN with distributional RL, dueling networks, and more

## Configuration

All hyperparameters can be configured via YAML files in the `config/` directory:

```yaml
environment:
  name: "grid_race"
  size: 5
  goal: [4, 4]

agents:
  agent1:
    algorithm: "ppo"
    learning_rate: 3e-4
    batch_size: 64
  agent2:
    algorithm: "dqn"
    learning_rate: 1e-3
    epsilon_decay: 0.995

training:
  episodes: 1000
  max_steps: 100
  save_frequency: 100
```

## Monitoring

Training progress is automatically logged to:
- **TensorBoard**: `tensorboard --logdir logs/`
- **Weights & Biases**: Configure with `wandb login`

## Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=src tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

MIT License - see LICENSE file for details.
# Multi-Agent-Reinforcement-Learning-Project
