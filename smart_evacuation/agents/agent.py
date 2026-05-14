"""Agent dataclass and AgentStats for the multi-agent evacuation system.

Each Agent represents a simulated person with a unique position, movement speed,
and assigned evacuation path. AgentStats provides a snapshot of current
evacuation progress.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Agent:
    """A simulated person in the evacuation.

    Attributes
    ----------
    id : int
        Unique identifier for this agent.
    position : tuple[int, int]
        Current (row, col) position on the grid.
    speed : float
        Base movement speed in cells per time step.
    path : list[tuple[int, int]]
        Ordered list of (row, col) cells to follow toward the exit.
        The first element is the next cell to move to.
    evacuated : bool
        True if the agent has reached an exit cell.
    floor : int
        The floor level this agent is currently on.
    """

    id: int
    position: tuple[int, int]
    speed: float
    path: list[tuple[int, int]] = field(default_factory=list)
    evacuated: bool = False
    floor: int = 0


@dataclass
class AgentStats:
    """Snapshot of current evacuation statistics.

    Attributes
    ----------
    total : int
        Total number of agents spawned.
    evacuated : int
        Number of agents that have reached an exit.
    remaining : int
        Number of agents still evacuating.
    bottleneck_count : int
        Number of cells currently exceeding the congestion capacity threshold.
    avg_path_length : float
        Average remaining path length across all active (non-evacuated) agents.
    """

    total: int
    evacuated: int
    remaining: int
    bottleneck_count: int
    avg_path_length: float
