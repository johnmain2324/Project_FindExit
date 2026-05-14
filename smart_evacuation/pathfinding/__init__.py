"""Pathfinding package: risk-aware pathfinding for the Smart Evacuation System.

Public API:
    Pathfinder — Risk-aware pathfinding with A*, Dijkstra, BFS and path caching.
    PathResult — Dataclass containing path, cost, high-risk flag, and algorithm used.
"""

from .pathfinder import PathResult, Pathfinder

__all__ = [
    "PathResult",
    "Pathfinder",
]
