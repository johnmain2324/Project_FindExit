"""
dashboard.py  –  Left sidebar + Right panel, fully resize-aware.

Call resize(win_w, win_h) after every VIDEORESIZE event.
All button rects and font sizes are recomputed from the current window size.

Sidebar widths scale with the window:
    sidebar_w = clamp(win_w * 0.18, 180, 320)
"""

import pygame
from typing import Dict, Any, Optional, Tuple

# ── Colour palette ─────────────────────────────────────────────────────────────
C_PANEL      = (14,  18,  28)
C_BORDER_DIM = (0,   55,  38)
C_NEON       = (0,  255, 150)
C_NEON_DIM   = (0,  140,  80)
C_TEXT       = (150, 195, 170)
C_TEXT_DIM   = (70,  100,  82)
C_WHITE      = (215, 230, 220)
C_RED        = (255,  55,  55)
C_ORANGE     = (255, 140,   0)
C_BLUE       = (30,  144, 255)
C_YELLOW     = (255, 215,  50)
C_OBSTACLE   = (52,   58,  72)
C_WALKABLE   = (26,   30,  42)
C_SAFE_GREEN = (0,   200, 100)
C_DANGER_RED = (210,  38,  38)

# ── Tool IDs ───────────────────────────────────────────────────────────────────
TOOL_SET_POSITION = "set_position"
TOOL_SET_EXIT     = "set_exit"
TOOL_DRAW_WALL    = "draw_wall"
TOOL_SET_FIRE     = "set_fire"
TOOL_ERASE        = "erase"
TOOL_SET_SENSOR   = "set_sensor"
TOOL_SPAWN_AGENT  = "spawn_agent"

TOOLS_ORDER = [
    TOOL_SET_POSITION, TOOL_SET_EXIT,
    TOOL_DRAW_WALL,    TOOL_SET_FIRE,
    TOOL_ERASE,        TOOL_SET_SENSOR,
    TOOL_SPAWN_AGENT,
]
TOOL_LABELS = {
    TOOL_SET_POSITION: "Set User",
    TOOL_SET_EXIT:     "Set Exit",
    TOOL_DRAW_WALL:    "Draw Wall",
    TOOL_SET_FIRE:     "Set Fire",
    TOOL_ERASE:        "Erase",
    TOOL_SET_SENSOR:   "Sensor",
    TOOL_SPAWN_AGENT:  "Agent",
}
TOOL_ICONS = {
    TOOL_SET_POSITION: "@",
    TOOL_SET_EXIT:     "E",
    TOOL_DRAW_WALL:    "#",
    TOOL_SET_FIRE:     "F",
    TOOL_ERASE:        "X",
    TOOL_SET_SENSOR:   "S",
    TOOL_SPAWN_AGENT:  "A",
}
TOOL_ACCENT = {
    TOOL_SET_POSITION: C_BLUE,
    TOOL_SET_EXIT:     C_SAFE_GREEN,
    TOOL_DRAW_WALL:    C_OBSTACLE,
    TOOL_SET_FIRE:     C_ORANGE,
    TOOL_ERASE:        (160, 80, 80),
    TOOL_SET_SENSOR:   C_YELLOW,
    TOOL_SPAWN_AGENT:  C_BLUE,
}


# ── Button ─────────────────────────────────────────────────────────────────────

class Button:
    def __init__(self, rect: pygame.Rect, label: str,
                 icon: str = "", btn_id: str = "",
                 accent: Tuple = C_NEON):
        self.rect    = rect
        self.label   = label
        self.icon    = icon
        self.btn_id  = btn_id
        self.accent  = accent
        self.hovered = False
        self.active  = False

    def update_hover(self, pos: Tuple) -> None:
        self.hovered = self.rect.collidepoint(pos)

    def is_clicked(self, event: pygame.event.Event) -> bool:
        return (event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and self.rect.collidepoint(event.pos))

    def draw_tool(self, surface: pygame.Surface,
                  font_icon: pygame.font.Font,
                  font_lbl:  pygame.font.Font) -> None:
        if self.active:
            bg     = tuple(min(60, max(0, int(self.accent[i] * 0.22))) for i in range(3))
            border = self.accent
            tc     = self.accent
        elif self.hovered:
            bg     = tuple(min(255, int(self.accent[i] * 0.12)) for i in range(3))
            border = tuple(min(255, int(self.accent[i] * 0.70)) for i in range(3))
            tc     = C_WHITE
        else:
            bg, border, tc = C_PANEL, C_BORDER_DIM, C_TEXT

        pygame.draw.rect(surface, bg,     self.rect, border_radius=5)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=5)

        icon_s = font_icon.render(self.icon, True, tc)
        lbl_s  = font_lbl.render(self.label,  True, tc)

        # icon centred in upper 60 %, label in lower 40 %
        split = self.rect.y + int(self.rect.height * 0.55)
        surface.blit(icon_s, (self.rect.centerx - icon_s.get_width() // 2,
                               self.rect.y + max(4, (split - self.rect.y - icon_s.get_height()) // 2)))
        surface.blit(lbl_s,  (self.rect.centerx - lbl_s.get_width() // 2,
                               self.rect.bottom - lbl_s.get_height() - 4))

    def draw_action(self, surface: pygame.Surface,
                    font: pygame.font.Font,
                    color: Tuple = C_NEON) -> None:
        if self.active:
            # Active state (for save feedback)
            bg     = tuple(min(255, int(color[i] * 0.25)) for i in range(3))
            border = color
            tc     = C_WHITE
        elif self.hovered:
            bg     = tuple(min(255, int(color[i] * 0.15)) for i in range(3))
            border = color
            tc     = C_WHITE
        else:
            bg     = C_PANEL
            border = tuple(max(0, int(color[i] * 0.45)) for i in range(3))
            tc     = color

        pygame.draw.rect(surface, bg,     self.rect, border_radius=5)
        pygame.draw.rect(surface, border, self.rect, 2 if self.active else 1, border_radius=5)

        icon_s = font.render(self.icon,  True, tc)
        lbl_s  = font.render(self.label, True, tc)
        total  = icon_s.get_width() + 5 + lbl_s.get_width()
        x  = self.rect.centerx - total // 2
        cy = self.rect.centery - lbl_s.get_height() // 2
        surface.blit(icon_s, (x, cy))
        surface.blit(lbl_s,  (x + icon_s.get_width() + 5, cy))


# ── Dashboard ──────────────────────────────────────────────────────────────────

class Dashboard:
    """
    Left sidebar + right info panel.

    Public interface:
        resize(win_w, win_h)          – call on every VIDEORESIZE
        handle_event(event) → str|None
        draw(surface, stats)

    Properties (read by main.py to compute grid area):
        .left_w   – current left sidebar width
        .right_w  – current right panel width
        .top_h    – top bar height (fixed 30 px)
    """

    TOP_H = 30

    def __init__(self, win_width: int = 1400, win_height: int = 800):
        pygame.font.init()
        self.active_tool: str = TOOL_SET_POSITION
        self._tick = 0
        self.tool_buttons: Dict[str, Button] = {}
        self._action_buttons: list = []

        # Overlay toggle state
        self.overlay_heatmap: bool = False
        self.overlay_smoke: bool = False
        self.overlay_fire: bool = True  # Fire animation on by default
        self._overlay_buttons: Dict[str, Button] = {}

        # Floor selector state
        self.current_floor: int = 0
        self.total_floors: int = 1
        self._floor_btn_up: Optional[Button] = None
        self._floor_btn_down: Optional[Button] = None

        # Notification state
        self._reroute_notification_timer: int = 0
        self._no_safe_route_warning: bool = False

        # Font attributes – initialised in _build_fonts(), declared here for pylint
        self.font_title: pygame.font.Font = pygame.font.Font(None, 14)
        self.font_body:  pygame.font.Font = pygame.font.Font(None, 14)
        self.font_small: pygame.font.Font = pygame.font.Font(None, 12)
        self.font_value: pygame.font.Font = pygame.font.Font(None, 28)
        self.font_icon:  pygame.font.Font = pygame.font.Font(None, 18)
        self.font_label: pygame.font.Font = pygame.font.Font(None, 11)
        self.font_btn:   pygame.font.Font = pygame.font.Font(None, 13)

        # Action button attributes – initialised in _build_buttons()
        _dummy = pygame.Rect(0, 0, 1, 1)
        self.btn_browse   = Button(_dummy, "")
        self.btn_simulate = Button(_dummy, "")
        self.btn_save_map = Button(_dummy, "")
        self.btn_load_map = Button(_dummy, "")
        self.btn_reset    = Button(_dummy, "")

        # fonts are rebuilt in resize()
        self._fonts_built_for: Tuple = (-1, -1)
        self.resize(win_width, win_height)

    # ── Resize ─────────────────────────────────────────────────────────────────

    def resize(self, win_w: int, win_h: int) -> None:
        """Recompute all layout metrics and rebuild button rects."""
        self.win_w = win_w
        self.win_h = win_h

        # Sidebar widths: 18 % of window, clamped 180–320 px
        sw = int(win_w * 0.18)
        self.left_w  = max(180, min(320, sw))
        self.right_w = self.left_w
        self.right_x = win_w - self.right_w

        # Rebuild fonts scaled to sidebar width
        self._build_fonts()
        self._build_buttons()

    # ── Fonts ──────────────────────────────────────────────────────────────────

    def _build_fonts(self) -> None:
        if (self.win_w, self.win_h) == self._fonts_built_for:
            return
        self._fonts_built_for = (self.win_w, self.win_h)

        # Scale font sizes with sidebar width
        scale = self.left_w / 280.0
        mono  = ["Consolas", "Courier New", "Lucida Console", "monospace"]

        def fs(base: int) -> int:
            return max(8, int(base * scale))

        self.font_title = self._sys(mono, fs(13), bold=True)
        self.font_body  = self._sys(mono, fs(13))
        self.font_small = self._sys(mono, fs(11))
        self.font_value = self._sys(mono, fs(26), bold=True)
        self.font_icon  = self._sys(mono, fs(17), bold=True)
        self.font_label = self._sys(mono, fs(10))
        self.font_btn   = self._sys(mono, fs(12), bold=True)

    @staticmethod
    def _sys(names, size, bold=False):
        for n in names:
            try:
                f = pygame.font.SysFont(n, size, bold=bold)
                if f:
                    return f
            except pygame.error:
                pass
        return pygame.font.Font(None, size + 4)

    # ── Button layout ──────────────────────────────────────────────────────────

    def _build_buttons(self) -> None:
        PAD     = max(8, int(self.left_w * 0.054))   # ~15 px at 280
        GAP     = max(6, int(self.left_w * 0.043))   # ~12 px
        COLS    = 2
        avail_w = self.left_w - PAD * 2
        btn_w   = (avail_w - GAP) // COLS

        # Tool button height: proportional to window height
        BTN_H = max(40, int(self.win_h * 0.068))

        # Legend section height estimate (6 rows × ~17 px + header ~20 px)
        legend_h = int(self.win_h * 0.16)
        start_y  = self.TOP_H + legend_h + 30   # below legend + "TOOLS" header

        self.tool_buttons = {}
        for i, tid in enumerate(TOOLS_ORDER):
            col = i % COLS
            row = i // COLS
            x   = PAD + col * (btn_w + GAP)
            y   = start_y + row * (BTN_H + GAP)
            btn = Button(pygame.Rect(x, y, btn_w, BTN_H),
                         TOOL_LABELS[tid], TOOL_ICONS[tid],
                         tid, TOOL_ACCENT[tid])
            btn.active = (tid == self.active_tool)
            self.tool_buttons[tid] = btn

        rows_used = (len(TOOLS_ORDER) + COLS - 1) // COLS
        action_y  = start_y + rows_used * (BTN_H + GAP) + GAP + 8
        action_h  = max(28, int(self.win_h * 0.044))

        self.btn_browse   = Button(pygame.Rect(PAD, action_y,                        avail_w, action_h), "BROWSE BLUEPRINT", ">", "browse",   C_BLUE)
        self.btn_simulate = Button(pygame.Rect(PAD, action_y + (action_h + GAP),     avail_w, action_h), "SIMULATE",         ">", "simulate", C_NEON)
        self.btn_save_map = Button(pygame.Rect(PAD, action_y + (action_h + GAP) * 2, avail_w, action_h), "SAVE MAP",         "S", "save_map", C_SAFE_GREEN)
        self.btn_load_map = Button(pygame.Rect(PAD, action_y + (action_h + GAP) * 3, avail_w, action_h), "LOAD MAP",         "L", "load_map", C_YELLOW)
        self.btn_reset    = Button(pygame.Rect(PAD, action_y + (action_h + GAP) * 4, avail_w, action_h), "RESET FLOOR",      "o", "reset",    C_TEXT_DIM)
        self._action_buttons = [self.btn_browse, self.btn_simulate, self.btn_save_map, self.btn_load_map, self.btn_reset]

        # Overlay toggle buttons removed per user request
        self._overlay_buttons = {}

        # Floor selector buttons
        floor_y = action_y + (action_h + GAP) * 5 + GAP
        overlay_h = max(24, int(self.win_h * 0.034))
        floor_btn_w = max(28, int(avail_w * 0.2))
        self._floor_btn_up = Button(
            pygame.Rect(PAD, floor_y, floor_btn_w, overlay_h),
            "^", "^", "floor_up", C_NEON
        )
        self._floor_btn_down = Button(
            pygame.Rect(PAD + floor_btn_w + GAP, floor_y, floor_btn_w, overlay_h),
            "v", "v", "floor_down", C_NEON
        )

    # ── Event handling ─────────────────────────────────────────────────────────

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        if event.type == pygame.MOUSEMOTION:
            for btn in self.tool_buttons.values():
                btn.update_hover(event.pos)
            for btn in self._action_buttons:
                btn.update_hover(event.pos)
            for btn in self._overlay_buttons.values():
                btn.update_hover(event.pos)
            if self._floor_btn_up:
                self._floor_btn_up.update_hover(event.pos)
            if self._floor_btn_down:
                self._floor_btn_down.update_hover(event.pos)

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for tid, btn in self.tool_buttons.items():
                if btn.is_clicked(event):
                    self._set_active_tool(tid)
                    return tid
            for btn in self._action_buttons:
                if btn.is_clicked(event):
                    return btn.btn_id
            # Overlay toggles
            for btn_id, btn in self._overlay_buttons.items():
                if btn.is_clicked(event):
                    self._toggle_overlay(btn_id)
                    return btn_id
            # Floor selector
            if self._floor_btn_up and self._floor_btn_up.is_clicked(event):
                self._change_floor(1)
                return "floor_up"
            if self._floor_btn_down and self._floor_btn_down.is_clicked(event):
                self._change_floor(-1)
                return "floor_down"
        return None

    def set_save_feedback(self, active: bool = True) -> None:
        """Activate visual feedback for save button (green border for 1 second)."""
        if hasattr(self, 'btn_save_map'):
            self.btn_save_map.active = active

    def _set_active_tool(self, tool_id: str) -> None:
        self.active_tool = tool_id
        for tid, btn in self.tool_buttons.items():
            btn.active = (tid == tool_id)

    def _toggle_overlay(self, btn_id: str) -> None:
        """Toggle an overlay on/off."""
        if btn_id == "toggle_heatmap":
            self.overlay_heatmap = not self.overlay_heatmap
            self._overlay_buttons[btn_id].active = self.overlay_heatmap
        elif btn_id == "toggle_smoke":
            self.overlay_smoke = not self.overlay_smoke
            self._overlay_buttons[btn_id].active = self.overlay_smoke
        elif btn_id == "toggle_fire":
            self.overlay_fire = not self.overlay_fire
            self._overlay_buttons[btn_id].active = self.overlay_fire

    def _change_floor(self, direction: int) -> None:
        """Change the active floor by direction (+1 up, -1 down)."""
        new_floor = self.current_floor + direction
        if 0 <= new_floor < self.total_floors:
            self.current_floor = new_floor

    def set_total_floors(self, count: int) -> None:
        """Set the total number of floors available."""
        self.total_floors = max(1, count)
        if self.current_floor >= self.total_floors:
            self.current_floor = self.total_floors - 1

    def notify_reroute(self) -> None:
        """Trigger a reroute notification (displayed for ~60 frames)."""
        self._reroute_notification_timer = 60

    def set_no_safe_route(self, active: bool = True) -> None:
        """Set or clear the 'No Safe Route' warning."""
        self._no_safe_route_warning = active

    # ── Drawing ────────────────────────────────────────────────────────────────

    def draw(self, surface: pygame.Surface, stats: Dict[str, Any]) -> None:
        self._tick += 1
        self._draw_left(surface)
        self._draw_right(surface, stats)

    # ── Left sidebar ───────────────────────────────────────────────────────────

    def _draw_left(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, C_PANEL,
                         pygame.Rect(0, 0, self.left_w, self.win_h))
        pygame.draw.line(surface, C_BORDER_DIM,
                         (self.left_w - 1, 0), (self.left_w - 1, self.win_h))

        PAD = max(8, int(self.left_w * 0.054))
        y   = self.TOP_H + 8

        y = self._section_hdr(surface, "LEGEND", y, x=PAD)
        y += 5
        for label, color in [
            ("Wall / Obstacle",    C_OBSTACLE),
            ("Walkable Space",     C_WALKABLE),
            ("Fire / Danger Zone", C_ORANGE),
            ("Exit Point",         C_SAFE_GREEN),
            ("Your Position",      C_BLUE),
            ("Safe Path",          C_NEON),
        ]:
            y = self._legend_row(surface, label, color, y, x=PAD)
            y += 3

        y += 8
        y = self._section_hdr(surface, "TOOLS", y, x=PAD)

        for btn in self.tool_buttons.values():
            btn.draw_tool(surface, self.font_icon, self.font_label)

        action_colors = {"browse": C_BLUE, "simulate": C_NEON, "save_map": C_SAFE_GREEN, "load_map": C_YELLOW, "reset": C_TEXT_DIM}
        for btn in self._action_buttons:
            btn.draw_action(surface, self.font_btn,
                            color=action_colors.get(btn.btn_id, C_NEON))

        # Overlay toggle buttons
        for btn in self._overlay_buttons.values():
            btn.draw_action(surface, self.font_btn,
                            color=btn.accent)

        # Floor selector
        if self.total_floors > 1 and self._floor_btn_up and self._floor_btn_down:
            floor_y = self._floor_btn_up.rect.y
            # Draw floor label
            floor_label = self.font_small.render(
                f"FLOOR {self.current_floor + 1}/{self.total_floors}",
                True, C_NEON
            )
            label_x = self._floor_btn_down.rect.right + 8
            surface.blit(floor_label, (label_x, floor_y + 4))
            self._floor_btn_up.draw_action(surface, self.font_btn, C_NEON)
            self._floor_btn_down.draw_action(surface, self.font_btn, C_NEON)

        # Hint text – only if there's room
        hint_y = self.win_h - 55
        if hint_y > self.btn_reset.rect.bottom + 5:
            for line in ["Click → place", "Drag → draw", "Path auto-updates"]:
                s = self.font_small.render(line, True, C_TEXT_DIM)
                surface.blit(s, (PAD, hint_y))
                hint_y += s.get_height() + 2

    # ── Right panel ────────────────────────────────────────────────────────────

    def _draw_right(self, surface: pygame.Surface, stats: Dict[str, Any]) -> None:
        rx  = self.right_x
        rw  = self.right_w
        PAD = max(8, int(rw * 0.054))

        pygame.draw.rect(surface, C_PANEL,
                         pygame.Rect(rx, 0, rw, self.win_h))
        pygame.draw.line(surface, C_BORDER_DIM,
                         (rx, 0), (rx, self.win_h))

        path_len   = stats.get("path_len",   0)
        algorithm  = stats.get("algorithm",  "A*")
        start_pos  = stats.get("start_pos",  None)
        simulated  = stats.get("simulated",  False)
        fire_count = stats.get("fire_count", 0)

        # Extended stats (from simulation)
        danger_level   = stats.get("danger_level", None)  # "Safe"/"Caution"/"Danger"/"Critical"
        escape_time    = stats.get("escape_time", None)
        agents_total   = stats.get("agents_total", 0)
        agents_evac    = stats.get("agents_evacuated", 0)
        agents_remain  = stats.get("agents_remaining", 0)
        bottleneck_cnt = stats.get("bottleneck_count", 0)
        fire_spread_pct = stats.get("fire_spread_pct", 0.0)
        active_sensors = stats.get("active_sensors", 0)
        total_walkable = stats.get("total_walkable", 0)

        dist_m = path_len * 1.5
        time_s = dist_m / 1.4 if dist_m > 0 else 0

        # Determine risk label/color from danger_level or fire_count
        if danger_level:
            risk_label = danger_level
            if danger_level == "Safe":
                risk_color = C_SAFE_GREEN
            elif danger_level == "Caution":
                risk_color = C_YELLOW
            elif danger_level == "Danger":
                risk_color = C_RED
            else:  # Critical
                risk_color = (180, 0, 180)
        else:
            if fire_count == 0:
                risk_label, risk_color = "Safe",    C_SAFE_GREEN
            elif fire_count < 3:
                risk_label, risk_color = "Caution", C_YELLOW
            else:
                risk_label, risk_color = "Danger",  C_RED

        ix = rx + PAD
        iw = rw - PAD * 2
        cy = self.TOP_H + 8

        # Risk Level
        cy = self._section_hdr(surface, "RISK LEVEL", cy, x=ix)
        cy += 4
        badge_h = max(22, int(self.win_h * 0.034))
        badge   = pygame.Rect(ix, cy, iw, badge_h)
        pygame.draw.rect(surface,
                         tuple(max(0, int(c * 0.18)) for c in risk_color),
                         badge, border_radius=4)
        pygame.draw.rect(surface, risk_color, badge, 1, border_radius=4)
        check = "v" if risk_label == "Safe" else "!"
        rl = self.font_body.render(f"{check}  {risk_label}", True, risk_color)
        surface.blit(rl, (ix + 8, cy + (badge_h - rl.get_height()) // 2))
        cy += badge_h + 8

        # Reroute notification
        if self._reroute_notification_timer > 0:
            self._reroute_notification_timer -= 1
            notif_color = C_YELLOW
            notif_text = self.font_small.render("! PATH RECALCULATED", True, notif_color)
            surface.blit(notif_text, (ix, cy))
            cy += notif_text.get_height() + 4

        # No Safe Route warning
        if self._no_safe_route_warning:
            warn_color = C_RED
            warn_rect = pygame.Rect(ix, cy, iw, badge_h)
            pygame.draw.rect(surface, (40, 0, 0), warn_rect, border_radius=4)
            pygame.draw.rect(surface, warn_color, warn_rect, 2, border_radius=4)
            warn_text = self.font_body.render("! NO SAFE ROUTE", True, warn_color)
            surface.blit(warn_text, (ix + 8, cy + (badge_h - warn_text.get_height()) // 2))
            cy += badge_h + 8

        # Status
        cy = self._section_hdr(surface, "STATUS", cy, x=ix)
        cy += 5

        cy = self._mini_label(surface, "DISTANCE", ix, cy)
        dv = self.font_value.render(str(path_len), True, C_NEON)
        surface.blit(dv, (ix, cy))
        unit = self.font_small.render(" cells", True, C_TEXT_DIM)
        surface.blit(unit, (ix + dv.get_width(),
                             cy + dv.get_height() - unit.get_height()))
        cy += dv.get_height() + 1
        surface.blit(self.font_small.render(f"~{dist_m:.0f} m to exit",
                                             True, C_TEXT_DIM), (ix, cy))
        cy += self.font_small.get_height() + 6

        cy = self._mini_label(surface, "EST. TIME", ix, cy)
        # Use simulation escape time if available, otherwise estimate from path
        display_time = escape_time if escape_time is not None else time_s
        tv = self.font_value.render(f"{display_time:.0f}", True, C_NEON)
        surface.blit(tv, (ix, cy))
        surface.blit(self.font_small.render(" sec", True, C_TEXT_DIM),
                     (ix + tv.get_width(),
                      cy + tv.get_height() - self.font_small.get_height()))
        cy += tv.get_height() + 1
        walk = f"{display_time/60:.1f} min walk" if display_time > 0 else "—"
        surface.blit(self.font_small.render(walk, True, C_TEXT_DIM), (ix, cy))
        cy += self.font_small.get_height() + 8

        self._divider(surface, ix, cy, iw); cy += 8

        # Agent Statistics (Task 19.5)
        if agents_total > 0:
            cy = self._section_hdr(surface, "AGENTS", cy, x=ix)
            cy += 5
            for lbl, val in [
                ("Total",       str(agents_total)),
                ("Evacuated",   str(agents_evac)),
                ("Remaining",   str(agents_remain)),
                ("Bottlenecks", str(bottleneck_cnt)),
            ]:
                cy = self._kv_row(surface, lbl, val, ix, iw, cy)
            cy += 6
            self._divider(surface, ix, cy, iw); cy += 8

        # Fire & Sensors
        cy = self._section_hdr(surface, "ENVIRONMENT", cy, x=ix)
        cy += 5
        fire_pct_str = f"{fire_spread_pct:.1f}%" if fire_spread_pct > 0 else f"{fire_count} cells"
        for lbl, val in [
            ("Fire Spread",    fire_pct_str),
            ("Active Sensors", str(active_sensors)),
        ]:
            cy = self._kv_row(surface, lbl, val, ix, iw, cy)
        cy += 6

        self._divider(surface, ix, cy, iw); cy += 8

        # Path Info
        cy = self._section_hdr(surface, "PATH INFO", cy, x=ix)
        cy += 5
        pos_str    = f"{start_pos[0]}:{start_pos[1]}" if start_pos else "—"
        status_str = "ACTIVE" if simulated else "STATIC"
        for lbl, val in [
            ("Waypoints", str(path_len)),
            ("Position",  pos_str),
            ("Algorithm", algorithm),
            ("Status",    status_str),
        ]:
            cy = self._kv_row(surface, lbl, val, ix, iw, cy)
        cy += 6

        self._divider(surface, ix, cy, iw); cy += 8

        # Path Safety bar
        cy = self._section_hdr(surface, "PATH SAFETY", cy, x=ix)
        cy += 6
        bar_h  = max(8, int(self.win_h * 0.014))
        bar    = pygame.Rect(ix, cy, iw, bar_h)
        pygame.draw.rect(surface, (25, 35, 30), bar, border_radius=4)
        safety = max(0.0, 1.0 - min(1.0, fire_count / 10.0))
        fw     = int(iw * safety)
        if fw > 0:
            pygame.draw.rect(surface,
                             self._lerp(C_DANGER_RED, C_SAFE_GREEN, safety),
                             pygame.Rect(ix, cy, fw, bar_h), border_radius=4)
        pygame.draw.rect(surface, C_BORDER_DIM, bar, 1, border_radius=4)
        cy += bar_h + 3
        cl = self.font_small.render("CLEAR",  True, C_TEXT_DIM)
        dn = self.font_small.render("DANGER", True, C_TEXT_DIM)
        surface.blit(cl, (ix, cy))
        surface.blit(dn, (ix + iw - dn.get_width(), cy))
        cy += cl.get_height() + 8

        self._divider(surface, ix, cy, iw); cy += 8

        # Algorithm
        cy = self._section_hdr(surface, "ALGORITHM", cy, x=ix)
        cy += 5
        surface.blit(self.font_body.render(algorithm, True, C_NEON), (ix, cy))
        cy += self.font_body.get_height() + 2
        surface.blit(self.font_small.render("(change in main.py)",
                                             True, C_TEXT_DIM), (ix, cy))

        # Active tool indicator (bottom)
        tl = TOOL_LABELS.get(self.active_tool, self.active_tool).upper()
        ts = self.font_small.render(f"TOOL: {tl}", True, C_NEON_DIM)
        surface.blit(ts, (rx + rw - ts.get_width() - PAD, self.win_h - 18))

    # ── Drawing helpers ────────────────────────────────────────────────────────

    def _section_hdr(self, surface: pygame.Surface,
                     text: str, y: int, x: int = 15) -> int:
        pygame.draw.rect(surface, C_NEON, pygame.Rect(x, y + 3, 3, 10))
        s = self.font_title.render(text, True, C_WHITE)
        surface.blit(s, (x + 8, y))
        return y + s.get_height() + 2

    def _legend_row(self, surface: pygame.Surface,
                    label: str, color: Tuple,
                    y: int, x: int = 15) -> int:
        box_s = max(9, int(self.left_w * 0.046))
        box   = pygame.Rect(x, y + 2, box_s, box_s)
        pygame.draw.rect(surface, color,       box, border_radius=2)
        pygame.draw.rect(surface, C_BORDER_DIM, box, 1, border_radius=2)
        s = self.font_small.render(label, True, C_TEXT)
        surface.blit(s, (x + box_s + 5, y))
        return y + s.get_height()

    def _divider(self, surface: pygame.Surface,
                 x: int, y: int, w: int) -> None:
        pygame.draw.line(surface, C_BORDER_DIM, (x, y), (x + w, y))

    def _mini_label(self, surface: pygame.Surface,
                    text: str, x: int, y: int) -> int:
        s = self.font_small.render(text, True, C_TEXT_DIM)
        surface.blit(s, (x, y))
        return y + s.get_height() + 2

    def _kv_row(self, surface: pygame.Surface,
                label: str, value: str,
                x: int, w: int, y: int) -> int:
        ls = self.font_small.render(label, True, C_TEXT_DIM)
        vs = self.font_small.render(value, True, C_NEON)
        surface.blit(ls, (x, y))
        surface.blit(vs, (x + w - vs.get_width(), y))
        return y + max(ls.get_height(), vs.get_height()) + 4

    @staticmethod
    def _lerp(c1: Tuple, c2: Tuple, t: float) -> Tuple:
        return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
