"""UI module — Dashboard, GridRender, and overlay helpers."""

from .dashboard import Dashboard
from .grid_render import GridRender
from .overlays import (
    risk_to_color,
    smoke_opacity,
    fire_intensity_color,
    calculate_escape_time,
)

__all__ = [
    "Dashboard",
    "GridRender",
    "risk_to_color",
    "smoke_opacity",
    "fire_intensity_color",
    "calculate_escape_time",
]
