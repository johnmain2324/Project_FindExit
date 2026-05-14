"""
grid_render.py  –  Draws the N×M grid, cell states, and the neon safe-path.

GridRender is fully resolution-independent: call resize(offset_x, offset_y,
area_w, area_h) whenever the window changes and every subsequent draw call
will use the new geometry automatically.
"""

import math
from typing import List, Optional, Tuple

import pygame

# ── Colours ────────────────────────────────────────────────────────────────────
C_GRID_BG     = (11,  14,  21)
C_GRID_LINE   = (24,  32,  44)
C_OBSTACLE    = (52,  58,  72)
C_FIRE_CORE   = (255, 110,   0)
C_FIRE_GLOW   = (180,  45,   0)
C_PATH        = (0,  255, 150)
C_PATH_GLOW   = (0,   90,  55)
C_START       = (30,  144, 255)
C_START_INNER = (190, 220, 255)
C_EXIT        = (0,  215,  80)
C_EXIT_BORDER = (0,  255, 110)
C_HEADER_BG   = (12,  16,  26)
C_HEADER_TEXT = (90,  150, 120)


class GridRender:
    """
    Renders the evacuation grid.

    Geometry is fully derived from (offset_x, offset_y, area_w, area_h).
    Call resize() after every window resize event.

    Cell size = min(area_w // cols, area_h // rows)  → always square, always fits.
    """

    def __init__(self,
                 rows: int = 25, cols: int = 40,
                 offset_x: int = 240, offset_y: int = 30,
                 grid_area_w: int = 920, grid_area_h: int = 770):
        self.rows = rows
        self.cols = cols
        self._exit_font: Optional[pygame.font.Font] = None
        self._last_cs   = -1   # track font rebuild
        self.resize(offset_x, offset_y, grid_area_w, grid_area_h)

    # ── Geometry update ────────────────────────────────────────────────────────

    def resize(self, offset_x: int, offset_y: int,
               area_w: int, area_h: int) -> None:
        """Recompute all geometry from the new available area."""
        self.offset_x = offset_x
        self.offset_y = offset_y

        cs_w = max(1, area_w // self.cols)
        cs_h = max(1, area_h // self.rows)
        self.cs = min(cs_w, cs_h)          # square cells

        self.grid_w = self.cs * self.cols
        self.grid_h = self.cs * self.rows

        # Invalidate cached font if cell size changed
        if self.cs != self._last_cs:
            self._exit_font = None
            self._last_cs   = self.cs

    # ── Public API ─────────────────────────────────────────────────────────────

    def draw_background(self, surface: pygame.Surface) -> None:
        """Fill the grid area with the background colour."""
        pygame.draw.rect(surface, C_GRID_BG,
                         pygame.Rect(self.offset_x, self.offset_y,
                                     self.grid_w, self.grid_h))

    def draw_header(self, surface: pygame.Surface, label: str = "") -> None:
        """Draw the thin header strip above the grid with an optional label."""
        header_rect = pygame.Rect(self.offset_x, 0, self.grid_w, self.offset_y)
        pygame.draw.rect(surface, C_HEADER_BG, header_rect)
        if label and self.offset_y >= 14:
            font = pygame.font.SysFont("Consolas", max(9, self.offset_y - 10))
            s = font.render(label, True, C_HEADER_TEXT)
            surface.blit(s, (self.offset_x + 8,
                              (self.offset_y - s.get_height()) // 2))

    def draw_grid(self, surface: pygame.Surface) -> None:
        """Draw horizontal and vertical grid lines."""
        ox, oy = self.offset_x, self.offset_y
        cs = self.cs
        for r in range(self.rows + 1):
            pygame.draw.line(surface, C_GRID_LINE,
                             (ox,               oy + r * cs),
                             (ox + self.grid_w, oy + r * cs))
        for c in range(self.cols + 1):
            pygame.draw.line(surface, C_GRID_LINE,
                             (ox + c * cs, oy),
                             (ox + c * cs, oy + self.grid_h))

    def draw_matrix(self, surface: pygame.Surface,
                    matrix,
                    start_pos: Tuple[int, int],
                    exit_pos:  Tuple[int, int],
                    tick: int = 0) -> None:
        """Draw all cell states (obstacles, fire, start, exit) onto surface."""
        for r in range(self.rows):
            for c in range(self.cols):
                state = int(matrix[r][c])
                if state == 1:
                    self._draw_obstacle(surface, r, c)
                elif state == 3:
                    self._draw_fire(surface, r, c, tick)
                elif state == 4:
                    self._draw_stairwell(surface, r, c)

        self._draw_exit( surface, exit_pos[0],  exit_pos[1],  tick)
        self._draw_start(surface, start_pos[0], start_pos[1], tick)

    def draw_overlays(self, surface: pygame.Surface,
                      risk_grid=None,
                      smoke_density=None,
                      heat_grid=None,
                      fire_mask=None,
                      agents=None,
                      stairwells: Optional[List[Tuple[int, int]]] = None,
                      sensor_positions=None,
                      show_heatmap: bool = False,
                      show_smoke: bool = False,
                      show_fire: bool = True,
                      tick: int = 0) -> None:
        """Draw overlay layers on top of the base grid.

        Integrates with the overlays module for heatmap, smoke, fire animation,
        agent markers, stairwell markers, and sensor markers.

        Parameters
        ----------
        surface : pygame.Surface
            Target surface to draw on.
        risk_grid : np.ndarray or None
            Risk scores for heatmap overlay.
        smoke_density : np.ndarray or None
            Smoke density for smoke overlay.
        heat_grid : np.ndarray or None
            Heat values for enhanced fire overlay.
        fire_mask : np.ndarray or None
            Boolean mask of fire cells.
        agents : list or None
            List of Agent objects to draw.
        stairwells : list or None
            List of (row, col) stairwell positions.
        sensor_positions : list or None
            List of (row, col, sensor_type, triggered) tuples.
        show_heatmap : bool
            Whether to render the heatmap overlay.
        show_smoke : bool
            Whether to render the smoke overlay.
        show_fire : bool
            Whether to render the enhanced fire overlay.
        tick : int
            Animation tick counter.
        """
        from smart_evacuation.ui.overlays import (
            render_heatmap_overlay,
            render_smoke_overlay,
            render_fire_overlay,
            draw_agent_markers,
            draw_stairwell_marker,
            draw_sensor_marker,
        )

        # Heatmap overlay
        if show_heatmap and risk_grid is not None:
            heatmap_surf = render_heatmap_overlay(
                risk_grid, self.cs, self.offset_x, self.offset_y, alpha=80
            )
            surface.blit(heatmap_surf, (self.offset_x, self.offset_y))

        # Smoke overlay
        if show_smoke and smoke_density is not None:
            smoke_surf = render_smoke_overlay(smoke_density, self.cs)
            surface.blit(smoke_surf, (self.offset_x, self.offset_y))

        # Enhanced fire overlay
        if show_fire and heat_grid is not None and fire_mask is not None:
            fire_surf = render_fire_overlay(heat_grid, fire_mask, self.cs, tick)
            surface.blit(fire_surf, (self.offset_x, self.offset_y))

        # Stairwell markers
        if stairwells:
            for r, c in stairwells:
                draw_stairwell_marker(surface, r, c, self.cs,
                                      self.offset_x, self.offset_y)

        # Sensor markers
        if sensor_positions:
            for item in sensor_positions:
                r, c = item[0], item[1]
                triggered = item[3] if len(item) > 3 else False
                draw_sensor_marker(surface, r, c, self.cs,
                                   self.offset_x, self.offset_y, triggered)

        # Agent markers (drawn last so they're on top)
        if agents:
            draw_agent_markers(surface, agents, self.cs,
                               self.offset_x, self.offset_y)

    def draw_smooth_path(self, surface: pygame.Surface,
                         path: List[Tuple[int, int]],
                         tick: int = 0) -> None:
        """Draw the evacuation path as a dashed neon line with glow."""
        _ = tick  # reserved for future animated dash offset
        if not path or len(path) < 2:
            return
        pts = [self._centre(r, c) for r, c in path]

        glow_w = max(3, self.cs // 5)
        line_w = max(1, self.cs // 10)

        pygame.draw.lines(surface, C_PATH_GLOW, False, pts, glow_w + 2)
        self._dashed_lines(surface, C_PATH, pts,
                           dash=max(5, self.cs // 3),
                           gap=max(3, self.cs // 5),
                           width=line_w)
        dot_r = max(1, self.cs // 8)
        for pt in pts[1:-1]:
            pygame.draw.circle(surface, C_PATH, pt, dot_r)

    def draw_background_image(self, surface: pygame.Surface,
                               img: pygame.Surface) -> None:
        """Blit a pre-scaled blueprint overlay onto the grid area."""
        surface.blit(img, (self.offset_x, self.offset_y))

    def pixel_to_cell(self, mx: int, my: int) -> Optional[Tuple[int, int]]:
        """Convert mouse pixel → (row, col). Returns None if outside grid."""
        gx = mx - self.offset_x
        gy = my - self.offset_y
        if 0 <= gx < self.grid_w and 0 <= gy < self.grid_h:
            return gy // self.cs, gx // self.cs
        return None

    # ── Cell drawing ───────────────────────────────────────────────────────────

    def _draw_obstacle(self, surface: pygame.Surface, r: int, c: int) -> None:
        pygame.draw.rect(surface, C_OBSTACLE, self._cell_rect(r, c))

    def _draw_stairwell(self, surface: pygame.Surface, r: int, c: int) -> None:
        """Draw a stairwell cell with a distinct purple marker."""
        rect = self._cell_rect(r, c)
        pygame.draw.rect(surface, (40, 25, 60), rect)
        # Triangle indicator
        pad = max(2, self.cs // 6)
        x = self.offset_x + c * self.cs
        y = self.offset_y + r * self.cs
        points = [
            (x + self.cs // 2, y + pad),
            (x + pad, y + self.cs - pad),
            (x + self.cs - pad, y + self.cs - pad),
        ]
        pygame.draw.polygon(surface, (180, 120, 255), points)
        pygame.draw.polygon(surface, (220, 180, 255), points, 1)

    def _draw_fire(self, surface: pygame.Surface,
                   r: int, c: int, tick: int) -> None:
        rect  = self._cell_rect(r, c)
        pulse = 0.55 + 0.45 * math.sin(tick * 0.13 + r * 0.7 + c * 0.5)
        glow  = tuple(int(C_FIRE_GLOW[i] * pulse) for i in range(3))
        core  = tuple(int(C_FIRE_CORE[i] * pulse) for i in range(3))
        pygame.draw.rect(surface, glow, rect)
        shrink = max(2, self.cs // 6)
        inner  = rect.inflate(-shrink * 2, -shrink * 2)
        if inner.width > 0 and inner.height > 0:
            pygame.draw.rect(surface, core, inner, border_radius=2)

    def _draw_start(self, surface: pygame.Surface,
                    r: int, c: int, tick: int) -> None:
        cx, cy = self._centre(r, c)
        radius = max(3, self.cs // 3)
        pulse  = int(radius * (0.75 + 0.25 * math.sin(tick * 0.1)))
        pygame.draw.circle(surface, C_START,       (cx, cy), pulse)
        pygame.draw.circle(surface, C_START_INNER, (cx, cy), max(2, pulse // 2))

    def _draw_exit(self, surface: pygame.Surface,
                   r: int, c: int, tick: int) -> None:
        rect  = self._cell_rect(r, c)
        pulse = 0.65 + 0.35 * math.sin(tick * 0.08)
        col   = tuple(int(C_EXIT[i] * pulse) for i in range(3))
        pygame.draw.rect(surface, col,           rect, border_radius=2)
        pygame.draw.rect(surface, C_EXIT_BORDER, rect, max(1, self.cs // 12),
                         border_radius=2)

        if self._exit_font is None:
            fs = max(6, self.cs // 3)
            self._exit_font = pygame.font.SysFont("Consolas", fs, bold=True)
        lbl = self._exit_font.render("EXIT", True, (0, 0, 0))
        if lbl.get_width() < rect.width and lbl.get_height() < rect.height:
            surface.blit(lbl, (rect.centerx - lbl.get_width() // 2,
                                rect.centery - lbl.get_height() // 2))

    # ── Geometry helpers ───────────────────────────────────────────────────────

    def _cell_rect(self, r: int, c: int) -> pygame.Rect:
        pad = 1 if self.cs > 6 else 0
        return pygame.Rect(
            self.offset_x + c * self.cs + pad,
            self.offset_y + r * self.cs + pad,
            self.cs - pad * 2,
            self.cs - pad * 2,
        )

    def _centre(self, r: int, c: int) -> Tuple[int, int]:
        half = self.cs // 2
        return (self.offset_x + c * self.cs + half,
                self.offset_y + r * self.cs + half)

    @staticmethod
    def _dashed_lines(surface: pygame.Surface, color: Tuple,
                      points: List[Tuple[int, int]],
                      dash: int = 8, gap: int = 4, width: int = 1) -> None:
        if len(points) < 2:
            return
        drawing   = True
        remainder = 0.0
        for i in range(len(points) - 1):
            x0, y0 = points[i]
            x1, y1 = points[i + 1]
            dx, dy  = x1 - x0, y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len == 0:
                continue
            ux, uy = dx / seg_len, dy / seg_len
            pos = remainder
            while pos < seg_len:
                end = min(pos + (dash if drawing else gap), seg_len)
                if drawing:
                    pygame.draw.line(
                        surface, color,
                        (int(x0 + ux * pos), int(y0 + uy * pos)),
                        (int(x0 + ux * end), int(y0 + uy * end)),
                        width,
                    )
                pos     = end
                drawing = not drawing
            remainder = pos - seg_len
