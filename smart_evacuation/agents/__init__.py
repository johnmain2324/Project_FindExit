"""Agents package: multi-agent evacuation simulation for the Smart Evacuation System.

Public API:
    Agent       — Dataclass representing a single evacuee.
    AgentStats  — Dataclass with evacuation statistics.
    AgentManager — Class managing agent spawning, movement, and congestion.
"""

from .agent import Agent, AgentStats
from .agent_manager import AgentManager

__all__ = [
    "Agent",
    "AgentStats",
    "AgentManager",
]
