"""Multi-agent reinforcement learning environments."""

from .grid_world import MultiAgentGridEnv, make_multi_agent_env

__all__ = ["MultiAgentGridEnv", "make_multi_agent_env"]
