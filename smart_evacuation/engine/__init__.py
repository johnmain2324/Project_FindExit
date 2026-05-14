"""Engine package: graph-based pathfinding for the Smart Evacuation System.

Public API:
    GraphManager   — Legacy graph-based pathfinding engine (A*, Dijkstra, BFS).
    ImageProcessor — Blueprint image processing for wall detection.
"""

from .graph_manager import GraphManager
from .image_processor import ImageProcessor

__all__ = [
    "GraphManager",
    "ImageProcessor",
]
