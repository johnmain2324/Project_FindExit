"""
overlays.py  –  Overlay rendering helpers for heatmap, smoke, fire, agents, and markers.

Provides pure functions for color computation (testable without pygame display)
and Surface-based overlay rendering for integration with GridRender.

All overlays use Surface alpha blending and are designed to maintain 30+ FPS.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

try:
    import pygame
except ImportError:  # pragma: no cover
    pygame = None  # type: ignore[assignment]


# ── Pure color computation functions (testable without pygame) ─────────────────


def risk_to_color(risk: float) -> Tuple[int, int, int]:
    """Map a risk score in [0.0, 1.0] to a green→yellow→red gradient.

    Gradient:
        0.0 → green  (0, 255, 0)
        0.5 → yellow (255, 255, 0)
        1.0 → red    (255, 0, 0)

    Linear interpolation between anchor points.

    Parameters
    ----------
    risk : float
        Risk score clamped to [0.0, 1.0].

    Returns
    -------
    tuple[int, int, int]
        RGB color tuple.
    """
    risk = max(0.0, min(1.0, risk))

    if risk <= 0.5:
        # Interpolate green → yellow (R increases from 0 to 255)
        t = risk / 0.5
        r = int(255 * t)
        g = 255
        b = 0
    else:
        # Interpolate yellow → red (G decreases from 255 to 0)
        t = (risk - 0.5) / 0.5
        r = 255
        g = int(255 * (1.0 - t))
        b = 0

    return (r, g, b)


def smoke_opacity(density: float) -> int:
    """Map smoke density [0.0, 1.0] to alpha value [0, 180].

    Parameters
    ----------
    density : float
        Smoke density clamped to [0.0, 1.0].

    Returns
    -------
    int
        Alpha value (0 = fully transparent, 180 = mostly opaque).
    """
    density = max(0.0, min(1.0, density))
    return int(180 * density)


def fire_intensity_color(heat: float) -> Tuple[int, int, int]:
    """Map heat value [0.0, 1.0] to fire color with intensity variation.

    Low heat → dark orange/red glow
    High heat → bright orange/yellow core

    Parameters
    ----------
    heat : float
        Heat value clamped to [0.0, 1.0].

    Returns
    -------
    tuple[int, int, int]
        RGB color tuple for fire rendering.
    """
    heat = max(0.0, min(1.0, heat))
    # Interpolate from dark red-orange (180, 45, 0) to bright orange-yellow (255, 200, 50)
    r = int(180 + 75 * heat)
    g = int(45 + 155 * heat)
    b = int(50 * heat)
    return (min(255, r), min(255, g), min(255, b))


def calculate_escape_time(agents: list) -> float:
    """Calculate estimated escape time as max(path_length / speed) across active agents.

    Parameters
    ----------
    agents : list
        List of agent-like objects with attributes:
        - evacuated: bool
        - path: list (remaining path cells)
        - speed: float (movement speed in cells per time step)

    Returns
    -------
    float
        Estimated escape time in time steps. Returns 0.0 if no active agents
        with paths exist.
    """
    max_time = 0.0
    for agent in agents:
        if agent.evacuated:
            continue
        path_length = len(agent.path)
        if path_length > 0 and agent.speed > 0:
            escape_time = path_length / agent.speed
            if escape_time > max_time:
                max_time = escape_time
    return max_time


# ── Pygame Surface-based overlay rendering ────────────────────────────────────


def render_heatmap_overlay(
    risk_grid: np.ndarray,
    cell_size: int,
    offset_x: int,
    offset_y: int,
    alpha: int = 100,
) -> "pygame.Surface":
    """Render a heatmap overlay Surface from a risk grid.

    Parameters
    ----------
    risk_grid : np.ndarray
        Float32 array of shape (rows, cols) with values in [0.0, 1.0].
    cell_size : int
        Size of each cell in pixels.
    offset_x : int
        X offset for the grid area.
    offset_y : int
        Y offset for the grid area.
    alpha : int
        Overall alpha for the overlay surface (0-255).

    Returns
    -------
    pygame.Surface
        Surface with heatmap colors rendered, ready to blit.
    """
    rows, cols = risk_grid.shape
    width = cols * cell_size
    height = rows * cell_size

    surface = pygame.Surface((width, height), pygame.SRCALPHA)

    for r in range(rows):
        for c in range(cols):
            risk = float(risk_grid[r, c])
            if risk > 0.01:  # Skip negligible risk for performance
                color = risk_to_color(risk)
                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)
                pygame.draw.rect(surface, (*color, alpha), rect)

    return surface


def render_smoke_overlay(
    density_grid: np.ndarray,
    cell_size: int,
) -> "pygame.Surface":
    """Render a smoke overlay Surface from a density grid.

    Parameters
    ----------
    density_grid : np.ndarray
        Float32 array of shape (rows, cols) with values in [0.0, 1.0].
    cell_size : int
        Size of each cell in pixels.

    Returns
    -------
    pygame.Surface
        Surface with semi-transparent grey smoke, ready to blit.
    """
    rows, cols = density_grid.shape
    width = cols * cell_size
    height = rows * cell_size

    surface = pygame.Surface((width, height), pygame.SRCALPHA)

    for r in range(rows):
        for c in range(cols):
            density = float(density_grid[r, c])
            if density > 0.01:  # Skip negligible smoke
                alpha = smoke_opacity(density)
                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)
                pygame.draw.rect(surface, (128, 128, 128, alpha), rect)

    return surface


def render_fire_overlay(
    heat_grid: np.ndarray,
    fire_mask: np.ndarray,
    cell_size: int,
    tick: int = 0,
) -> "pygame.Surface":
    """Render enhanced fire animation overlay based on heat values.

    Parameters
    ----------
    heat_grid : np.ndarray
        Float32 array of shape (rows, cols) with heat values in [0.0, 1.0].
    fire_mask : np.ndarray
        Boolean array of shape (rows, cols) indicating fire cells.
    cell_size : int
        Size of each cell in pixels.
    tick : int
        Animation tick for pulsing effect.

    Returns
    -------
    pygame.Surface
        Surface with fire animation, ready to blit.
    """
    import math

    rows, cols = heat_grid.shape
    width = cols * cell_size
    height = rows * cell_size

    surface = pygame.Surface((width, height), pygame.SRCALPHA)

    for r in range(rows):
        for c in range(cols):
            if fire_mask[r, c]:
                heat = float(heat_grid[r, c])
                color = fire_intensity_color(heat)

                # Pulsing animation based on tick and position
                pulse = 0.6 + 0.4 * math.sin(tick * 0.15 + r * 0.7 + c * 0.5)
                alpha = int(200 * pulse * max(0.3, heat))

                rect = pygame.Rect(c * cell_size, r * cell_size, cell_size, cell_size)
                pygame.draw.rect(surface, (*color, min(255, alpha)), rect)

                # Inner core for high heat
                if heat > 0.5:
                    shrink = max(2, cell_size // 4)
                    inner = rect.inflate(-shrink * 2, -shrink * 2)
                    if inner.width > 0 and inner.height > 0:
                        core_alpha = int(255 * heat * pulse)
                        pygame.draw.rect(
                            surface,
                            (255, 220, 100, min(255, core_alpha)),
                            inner,
                            border_radius=2,
                        )

    return surface


def draw_agent_markers(
    surface: "pygame.Surface",
    agents: list,
    cell_size: int,
    offset_x: int,
    offset_y: int,
) -> None:
    """Draw agent position markers on the given surface.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface to draw on.
    agents : list
        List of Agent objects with position and evacuated attributes.
    cell_size : int
        Size of each cell in pixels.
    offset_x : int
        X offset for the grid area.
    offset_y : int
        Y offset for the grid area.
    """
    for agent in agents:
        if agent.evacuated:
            continue
        r, c = agent.position
        cx = offset_x + c * cell_size + cell_size // 2
        cy = offset_y + r * cell_size + cell_size // 2
        radius = max(2, cell_size // 4)
        # Agent marker: cyan circle with white center
        pygame.draw.circle(surface, (0, 200, 255), (cx, cy), radius)
        pygame.draw.circle(surface, (220, 240, 255), (cx, cy), max(1, radius // 2))


def draw_stairwell_marker(
    surface: "pygame.Surface",
    row: int,
    col: int,
    cell_size: int,
    offset_x: int,
    offset_y: int,
) -> None:
    """Draw a stairwell marker (distinct triangle icon) at the given cell.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface to draw on.
    row : int
        Row of the stairwell cell.
    col : int
        Column of the stairwell cell.
    cell_size : int
        Size of each cell in pixels.
    offset_x : int
        X offset for the grid area.
    offset_y : int
        Y offset for the grid area.
    """
    x = offset_x + col * cell_size
    y = offset_y + row * cell_size
    pad = max(2, cell_size // 6)

    # Draw upward triangle (stairwell indicator)
    points = [
        (x + cell_size // 2, y + pad),
        (x + pad, y + cell_size - pad),
        (x + cell_size - pad, y + cell_size - pad),
    ]
    pygame.draw.polygon(surface, (180, 120, 255), points)
    pygame.draw.polygon(surface, (220, 180, 255), points, 1)


def draw_sensor_marker(
    surface: "pygame.Surface",
    row: int,
    col: int,
    cell_size: int,
    offset_x: int,
    offset_y: int,
    triggered: bool = False,
) -> None:
    """Draw a sensor marker (diamond icon) at the given cell.

    Parameters
    ----------
    surface : pygame.Surface
        Target surface to draw on.
    row : int
        Row of the sensor cell.
    col : int
        Column of the sensor cell.
    cell_size : int
        Size of each cell in pixels.
    offset_x : int
        X offset for the grid area.
    offset_y : int
        Y offset for the grid area.
    triggered : bool
        If True, draw in alert color (red); otherwise use neutral color.
    """
    x = offset_x + col * cell_size
    y = offset_y + row * cell_size
    cx = x + cell_size // 2
    cy = y + cell_size // 2
    half = max(2, cell_size // 3)

    # Diamond shape
    points = [
        (cx, cy - half),
        (cx + half, cy),
        (cx, cy + half),
        (cx - half, cy),
    ]
    color = (255, 60, 60) if triggered else (60, 200, 180)
    border_color = (255, 120, 120) if triggered else (100, 240, 220)

    pygame.draw.polygon(surface, color, points)
    pygame.draw.polygon(surface, border_color, points, 1)
