"""Core module — shared types, configuration, and simulation clock.

Public API:
    CellState       — IntEnum representing cell states in the simulation grid.
    Position        — Dataclass for 2D grid positions.
    SimulationConfig — Dataclass centralizing all tunable simulation parameters.
    SimulationClock — Class managing time-step advancement and pause state.
    Floor           — Dataclass representing a single building floor.
    BuildingManager — Class managing multiple floors and cross-floor pathfinding.
"""

from .types import CellState, Position
from .config import SimulationConfig
from .clock import SimulationClock
from .building import Floor, BuildingManager

__all__ = [
    "CellState",
    "Position",
    "SimulationConfig",
    "SimulationClock",
    "Floor",
    "BuildingManager",
]
