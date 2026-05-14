"""
main.py  –  Smart Building Evacuation System  v2.4
Grid: 40 cols × 25 rows  (smaller cells, more space)

Window is RESIZABLE.  On every resize event all components recompute their
geometry so nothing overlaps or gets clipped.

Layout (derived at runtime):
    [0 … left_w-1]              Left sidebar   (scales with window)
    [left_w … win_w-right_w-1]  Grid area      (fills remaining space)
    [win_w-right_w … win_w-1]   Right panel    (mirrors left_w)
    Top bar: TOP_H px (fixed)
"""
# pylint: disable=no-member  # pygame members live in C extension, not visible to pylint

import datetime
import json
import os
import sys
import tkinter as tk
import tkinter.filedialog as tkfiledialog
import tkinter.messagebox as tkmessagebox
import tkinter.ttk as tkttk

import pygame

import numpy as np

# sys.path manipulation must come before local imports
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# pylint: disable=wrong-import-position  # local imports require sys.path setup above
from engine.graph_manager import GraphManager       # noqa: E402
from engine.image_processor import ImageProcessor   # noqa: E402
from ui.grid_render import GridRender               # noqa: E402
from ui.dashboard import (                          # noqa: E402
    Dashboard,
    TOOL_SET_POSITION, TOOL_SET_EXIT,
    TOOL_DRAW_WALL, TOOL_SET_FIRE, TOOL_ERASE,
    TOOL_SET_SENSOR, TOOL_SPAWN_AGENT,
)
from core.config import SimulationConfig            # noqa: E402
from core.building import BuildingManager           # noqa: E402
from sensors.sensor_system import SensorSystem, SensorType  # noqa: E402
from agents.agent_manager import AgentManager       # noqa: E402
from pathfinding.pathfinder import Pathfinder       # noqa: E402
from risk.risk_map import RiskMapSystem             # noqa: E402
from vision.gemini_scanner import scan_blueprint_with_gemini  # noqa: E402
# pylint: enable=wrong-import-position

# ── Fixed constants ────────────────────────────────────────────────────────────
ROWS, COLS = 50, 80          # grid dimensions (smaller cells for detailed blueprints)
TOP_H = 30                   # top bar height (px) – never changes
DEFAULT_ALGO = "A*"          # "A*" | "Dijkstra" | "BFS"
MIN_WIN_W = 700
MIN_WIN_H = 480
INIT_WIN_W = 1400
INIT_WIN_H = 820

DEFAULT_IMG = os.path.join(os.path.dirname(__file__), "data", "ban-ve-nha.jpg")
SAVE_MAP_PATH = os.path.join(os.path.dirname(__file__), "data", "saved_map.json")
MAPS_DIR = os.path.join(os.path.dirname(__file__), "data", "maps")


# ── Layout helper ──────────────────────────────────────────────────────────────

def compute_layout(win_w: int, win_h: int, left_w: int, right_w: int):
    """Return (grid_offset_x, grid_offset_y, grid_area_w, grid_area_h)."""
    gx = left_w
    gy = TOP_H
    gw = max(1, win_w - left_w - right_w)
    gh = max(1, win_h - TOP_H)
    return gx, gy, gw, gh


# ── File dialog ────────────────────────────────────────────────────────────────

def open_file_dialog() -> "str | None":
    """Open a native file dialog to select a blueprint image. Returns path or None."""
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = tkfiledialog.askopenfilename(
            title="Select Blueprint Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                       ("All files", "*.*")],
        )
        root.destroy()
        return path if path else None
    except tk.TclError as e:
        print(f"[filedialog] {e}")
        return None


def _load_map_files_metadata(maps_dir: str) -> list:
    """Scan maps_dir and return a list of dicts with metadata for each JSON map."""
    map_files = []
    for filename in os.listdir(maps_dir):
        if not filename.endswith('.json'):
            continue
        filepath = os.path.join(maps_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            meta = data.get('meta', {})
            map_files.append({
                'filename': filename,
                'filepath': filepath,
                'saved_at': meta.get('saved_at', 'Unknown'),
                'rows': meta.get('rows', 0),
                'cols': meta.get('cols', 0),
                'obstacles': len(data.get('obstacles', [])),
                'fires': len(data.get('fires', [])),
            })
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    map_files.sort(key=lambda x: x['saved_at'], reverse=True)
    return map_files


def _build_map_list_dialog(root: tk.Tk, map_files: list) -> tuple:
    """Build and return (tree, selected_path) widgets inside root."""
    selected_path: list[str | None] = [None]

    def on_select():
        selection = tree.selection()
        if selection:
            item = tree.item(selection[0])
            selected_path[0] = item['values'][5]
            root.destroy()

    def on_double_click(_event):
        on_select()

    def on_cancel():
        root.destroy()

    frame = tkttk.Frame(root, padding="10")
    frame.grid(row=0, column=0, sticky="nsew")

    title_label = tkttk.Label(
        frame, text="Select a map to load:", font=('Arial', 12, 'bold')
    )
    title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10), sticky=tk.W)

    columns = ('filename', 'saved_at', 'size', 'obstacles', 'fires')
    tree = tkttk.Treeview(frame, columns=columns, show='headings', height=12)

    tree.heading('filename', text='Map Name')
    tree.heading('saved_at', text='Saved At')
    tree.heading('size', text='Size')
    tree.heading('obstacles', text='Walls')
    tree.heading('fires', text='Fires')

    tree.column('filename', width=200)
    tree.column('saved_at', width=180)
    tree.column('size', width=80)
    tree.column('obstacles', width=80)
    tree.column('fires', width=80)

    scrollbar = tkttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)

    for map_info in map_files:
        tree.insert('', tk.END, values=(
            map_info['filename'],
            map_info['saved_at'],
            f"{map_info['rows']}×{map_info['cols']}",
            map_info['obstacles'],
            map_info['fires'],
            map_info['filepath'],
        ))

    tree.grid(row=1, column=0, sticky="nsew")
    scrollbar.grid(row=1, column=1, sticky="ns")
    tree.bind('<Double-1>', on_double_click)

    button_frame = tkttk.Frame(frame)
    button_frame.grid(row=2, column=0, columnspan=2, pady=(10, 0))
    tkttk.Button(button_frame, text="Load Selected", command=on_select).pack(
        side=tk.LEFT, padx=5
    )
    tkttk.Button(button_frame, text="Cancel", command=on_cancel).pack(
        side=tk.LEFT, padx=5
    )

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(1, weight=1)

    if tree.get_children():
        tree.selection_set(tree.get_children()[0])
        tree.focus(tree.get_children()[0])

    return tree, selected_path


def show_map_list_dialog(maps_dir: str) -> "str | None":
    """
    Display a dialog showing all saved maps and let user select one.

    Returns the full path to the selected map file, or None if cancelled.
    """
    try:
        os.makedirs(maps_dir, exist_ok=True)
        map_files = _load_map_files_metadata(maps_dir)

        if not map_files:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            tkmessagebox.showinfo(
                "No Maps Found",
                (
                    f"No saved maps found in:\n{maps_dir}\n\n"
                    "Save a map first using 'SAVE MAP' button."
                ),
            )
            root.destroy()
            return None

        root = tk.Tk()
        root.title("Load Saved Map")
        root.geometry("700x400")
        root.attributes("-topmost", True)

        _tree, selected_path = _build_map_list_dialog(root, map_files)
        root.mainloop()
        return selected_path[0]

    except tk.TclError as e:
        print(f"[map_list_dialog] {e}")
        return None


# ── Blueprint loading ──────────────────────────────────────────────────────────

def load_blueprint(path: str, engine: GraphManager,
                   processor: ImageProcessor,
                   grid_w: int, grid_h: int) -> "pygame.Surface | None":
    """Scan blueprint → update engine, return scaled overlay surface.

    Tries Gemini AI first for intelligent wall detection, falls back to
    OpenCV-based processing if Gemini fails.
    """
    matrix = None

    # Try Gemini AI scanner first (understands room labels, doors, etc.)
    print("[main] Analyzing blueprint with Gemini AI...")
    matrix = scan_blueprint_with_gemini(path, rows=ROWS, cols=COLS)

    # Fall back to OpenCV if Gemini fails
    if matrix is None:
        print("[main] Gemini unavailable, falling back to OpenCV scanner...")
        matrix = processor.scan_blueprint(path)

    if matrix is not None:
        for r in range(ROWS):
            for c in range(COLS):
                if matrix[r, c] == 1:
                    engine.add_obstacle(r, c)
        wall_count = int(matrix.sum()) if hasattr(matrix, 'sum') else 0
        print(f"[main] Blueprint scanned: {path} ({wall_count} walls detected)")
    else:
        print(f"[main] Could not scan: {path}")

    try:
        raw = pygame.image.load(path)
        img = pygame.transform.scale(raw, (grid_w, grid_h))
        img.set_alpha(77)   # ~30 % opacity
        return img
    except (pygame.error, FileNotFoundError, OSError) as e:
        print(f"[main] Image load error: {e}")
        return None


def rescale_background(raw_path: str,
                       grid_w: int, grid_h: int) -> "pygame.Surface | None":
    """Re-scale an already-loaded blueprint to new grid dimensions."""
    try:
        raw = pygame.image.load(raw_path)
        img = pygame.transform.scale(raw, (grid_w, grid_h))
        img.set_alpha(77)
        return img
    except (pygame.error, FileNotFoundError, OSError):
        return None


# ── Path helper ────────────────────────────────────────────────────────────────

def recalc(engine: GraphManager, start, end, algo: str) -> list:
    """Recalculate the evacuation path using the given algorithm."""
    return engine.find_safe_path(start, end, algo) or []


# ── Top bar ────────────────────────────────────────────────────────────────────

def draw_top_bar(surface: pygame.Surface, win_w: int, tick: int) -> None:
    """Render the fixed top status bar onto surface."""
    pygame.draw.rect(surface, (8, 10, 16), pygame.Rect(0, 0, win_w, TOP_H))
    pygame.draw.line(surface, (0, 55, 38), (0, TOP_H - 1), (win_w, TOP_H - 1))

    fb = pygame.font.SysFont("Consolas", 12, bold=True)
    fr = pygame.font.SysFont("Consolas", 11)

    title = fb.render("SMART EVACUATION SYSTEM", True, (0, 220, 120))
    surface.blit(title, (10, (TOP_H - title.get_height()) // 2))

    sub = fr.render("v2.4 // EMERGENCY RESPONSE MODULE", True, (55, 95, 75))
    sub_x = 14 + title.get_width()
    if sub_x + sub.get_width() < win_w // 2 - 60:
        surface.blit(sub, (sub_x, (TOP_H - sub.get_height()) // 2))

    now = datetime.datetime.now().strftime("%H:%M:%S")
    blink = ">>" if (tick // 30) % 2 == 0 else "  "
    status = fr.render(f"{blink} STANDBY  |  {now}", True, (75, 125, 95))
    surface.blit(status, (win_w // 2 - status.get_width() // 2,
                           (TOP_H - status.get_height()) // 2))

    floor = fb.render("FLOOR 1  v", True, (0, 195, 100))
    surface.blit(floor, (win_w - floor.get_width() - 12,
                          (TOP_H - floor.get_height()) // 2))


def load_map_into_engine(engine: GraphManager, loaded_data: dict | None,
                         start_pos: tuple, exit_pos: tuple,
                         algorithm: str, fire_count: int) -> tuple:
    """
    Apply already-loaded map data to the app state and return updated values.

    NOTE: engine.load_map() already calls engine.reset() and rebuilds the
    graph internally — do NOT reset again here or the matrix will be wiped.

    Returns: (start_pos, exit_pos, algorithm, fire_count, current_path)
    """
    if not loaded_data:
        return start_pos, exit_pos, algorithm, fire_count, []

    start_pos = loaded_data.get("start", start_pos)
    exit_pos = loaded_data.get("exit", exit_pos)
    algorithm = loaded_data.get("algorithm", algorithm)
    fire_count = loaded_data.get("fire_count", 0)

    # engine.load_map() has already restored obstacles/fires into the graph.
    # Just recalculate the path with the restored state.
    current_path = recalc(engine, start_pos, exit_pos, algorithm)
    return start_pos, exit_pos, algorithm, fire_count, current_path


# ── Main helpers ───────────────────────────────────────────────────────────────

def _handle_save_map(engine, start_pos, exit_pos, algorithm, bg_raw_path, ui):
    """Save current map to a timestamped file and trigger UI feedback."""
    os.makedirs(MAPS_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    map_filepath = os.path.join(MAPS_DIR, f"map_{timestamp}.json")
    if engine.save_map(map_filepath, start_pos, exit_pos, algorithm, bg_raw_path or ""):
        ui.set_save_feedback(True)
        return True
    return False


def _handle_load_map(win_w, win_h, engine, start_pos, exit_pos, algorithm, fire_count):
    """Show map list dialog and load the selected map. Returns updated state tuple."""
    pygame.display.iconify()
    selected_map = show_map_list_dialog(MAPS_DIR)
    pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)

    if not selected_map:
        return None, start_pos, exit_pos, algorithm, fire_count, []

    loaded_data = engine.load_map(selected_map)
    start_pos, exit_pos, algorithm, fire_count, current_path = load_map_into_engine(
        engine, loaded_data, start_pos, exit_pos, algorithm, fire_count
    )
    print(f"[main] Loaded: {selected_map}")
    return selected_map, start_pos, exit_pos, algorithm, fire_count, current_path


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    """Entry point: initialise pygame, build UI, run the main event loop."""
    pygame.init()

    screen = pygame.display.set_mode(
        (INIT_WIN_W, INIT_WIN_H),
        pygame.RESIZABLE,
    )
    pygame.display.set_caption(
        "Smart Evacuation System  v2.4 // EMERGENCY RESPONSE MODULE"
    )
    clock = pygame.time.Clock()

    win_w, win_h = screen.get_size()

    # ── Core objects ──────────────────────────────────────────────────
    engine = GraphManager(ROWS, COLS)
    processor = ImageProcessor(ROWS, COLS, cell_threshold=0.12)
    ui = Dashboard(win_width=win_w, win_height=win_h)

    gx, gy, gw, gh = compute_layout(win_w, win_h, ui.left_w, ui.right_w)
    renderer = GridRender(rows=ROWS, cols=COLS,
                          offset_x=gx, offset_y=gy,
                          grid_area_w=gw, grid_area_h=gh)

    # ── State ─────────────────────────────────────────────────────────
    start_pos = (2, 2)
    exit_pos = (ROWS - 2, COLS - 2)
    algorithm = DEFAULT_ALGO
    current_path: list = []
    simulated = False
    fire_count = 0
    dragging = False
    tick = 0
    bg_img: "pygame.Surface | None" = None
    bg_raw_path: "str | None" = None

    save_notification_timer = 0
    save_notification_text = ""
    save_feedback_timer = 0

    # ── Simulation subsystems (Tasks 21.2, 21.3, 21.4) ───────────────
    sim_config = SimulationConfig()

    # Validate configuration at startup and log any out-of-range warnings
    config_warnings = sim_config.validate()
    for warning in config_warnings:
        print(f"[config] WARNING: {warning}")

    sensor_system = SensorSystem(sim_config)
    agent_manager = AgentManager(sim_config)
    agent_manager.initialize(ROWS, COLS)
    pathfinder = Pathfinder(engine, sim_config)
    risk_map = RiskMapSystem(sim_config)
    building_manager = BuildingManager(sim_config)

    # Add initial floor to building manager
    initial_grid = np.zeros((ROWS, COLS), dtype=np.int8)
    building_manager.add_floor(level=0, grid=initial_grid)
    ui.set_total_floors(building_manager.floor_count)

    # Auto-load most recent saved map on startup (only if grid size matches)
    if os.path.exists(MAPS_DIR):
        map_files = [f for f in os.listdir(MAPS_DIR) if f.endswith('.json')]
        if map_files:
            map_files.sort(
                key=lambda f: os.path.getmtime(os.path.join(MAPS_DIR, f)),
                reverse=True,
            )
            # Find first map that matches current grid size
            for map_file in map_files:
                map_path = os.path.join(MAPS_DIR, map_file)
                try:
                    with open(map_path, 'r', encoding='utf-8') as f:
                        meta = json.load(f).get('meta', {})
                    if meta.get('rows', 0) == ROWS and meta.get('cols', 0) == COLS:
                        loaded_data = engine.load_map(map_path)
                        start_pos, exit_pos, algorithm, fire_count, current_path = (
                            load_map_into_engine(
                                engine, loaded_data, start_pos, exit_pos, algorithm, fire_count
                            )
                        )
                        print(f"[main] Auto-loaded: {map_path}")
                        break
                except (json.JSONDecodeError, OSError):
                    continue

    if not current_path:
        current_path = recalc(engine, start_pos, exit_pos, algorithm)

    # ── Main loop ─────────────────────────────────────────────────────
    running = True
    while running:
        tick += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.VIDEORESIZE:
                win_w = max(MIN_WIN_W, event.w)
                win_h = max(MIN_WIN_H, event.h)
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
                ui.resize(win_w, win_h)
                gx, gy, gw, gh = compute_layout(win_w, win_h, ui.left_w, ui.right_w)
                renderer.resize(gx, gy, gw, gh)
                if bg_raw_path:
                    bg_img = rescale_background(
                        bg_raw_path, renderer.grid_w, renderer.grid_h
                    )

            action = ui.handle_event(event)

            if action == "browse":
                pygame.display.iconify()
                path = open_file_dialog()
                screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
                if path:
                    engine.reset()
                    fire_count = 0
                    simulated = False
                    bg_raw_path = path
                    bg_img = load_blueprint(
                        path, engine, processor, renderer.grid_w, renderer.grid_h
                    )
                    current_path = recalc(engine, start_pos, exit_pos, algorithm)

            elif action == "simulate":
                simulated = True
                current_path = recalc(engine, start_pos, exit_pos, algorithm)

            elif action == "save_map":
                if _handle_save_map(
                    engine, start_pos, exit_pos, algorithm, bg_raw_path, ui
                ):
                    save_notification_timer = 60
                    save_notification_text = "Map Saved!"
                    save_feedback_timer = 60

            elif action == "load_map":
                result = _handle_load_map(
                    win_w, win_h, engine, start_pos, exit_pos, algorithm, fire_count
                )
                selected_map, start_pos, exit_pos, algorithm, fire_count, current_path = result
                if selected_map:
                    simulated = False
                    save_notification_timer = 60
                    save_notification_text = "Map Loaded!"

            elif action == "reset":
                engine.reset()
                fire_count = 0
                simulated = False
                bg_img = None
                bg_raw_path = None
                current_path = []
                if os.path.exists(DEFAULT_IMG):
                    bg_raw_path = DEFAULT_IMG
                    bg_img = load_blueprint(
                        DEFAULT_IMG, engine, processor, renderer.grid_w, renderer.grid_h
                    )
                current_path = recalc(engine, start_pos, exit_pos, algorithm)

            elif action == "floor_up":
                # Switch to next floor up via BuildingManager
                levels = building_manager.get_floor_levels()
                current_level = building_manager.active_floor_level
                idx = levels.index(current_level) if current_level in levels else 0
                if idx < len(levels) - 1:
                    building_manager.set_active_floor(levels[idx + 1])
                    ui.current_floor = levels.index(levels[idx + 1])

            elif action == "floor_down":
                # Switch to previous floor down via BuildingManager
                levels = building_manager.get_floor_levels()
                current_level = building_manager.active_floor_level
                idx = levels.index(current_level) if current_level in levels else 0
                if idx > 0:
                    building_manager.set_active_floor(levels[idx - 1])
                    ui.current_floor = levels.index(levels[idx - 1])

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                cell = renderer.pixel_to_cell(*event.pos)
                if cell:
                    dragging = True
                    start_pos, exit_pos, fire_count, current_path = apply_tool(
                        cell, ui.active_tool, engine,
                        start_pos, exit_pos, fire_count, algorithm,
                        sensor_system=sensor_system,
                        agent_manager=agent_manager,
                    )

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False

            if event.type == pygame.MOUSEMOTION and dragging:
                cell = renderer.pixel_to_cell(*event.pos)
                if cell and ui.active_tool in (TOOL_DRAW_WALL, TOOL_SET_FIRE, TOOL_ERASE):
                    start_pos, exit_pos, fire_count, current_path = apply_tool(
                        cell, ui.active_tool, engine,
                        start_pos, exit_pos, fire_count, algorithm,
                        sensor_system=sensor_system,
                        agent_manager=agent_manager,
                    )

        # ── Update timers ─────────────────────────────────────────────
        if save_notification_timer > 0:
            save_notification_timer -= 1

        if save_feedback_timer > 0:
            save_feedback_timer -= 1
            if save_feedback_timer == 0:
                ui.set_save_feedback(False)

        # ── Render ────────────────────────────────────────────────────
        screen.fill((10, 12, 18))

        renderer.draw_background(screen)
        if bg_img:
            renderer.draw_background_image(screen, bg_img)
        renderer.draw_grid(screen)
        renderer.draw_matrix(screen, engine.matrix, start_pos, exit_pos, tick)
        if current_path:
            renderer.draw_smooth_path(screen, current_path, tick)
        renderer.draw_header(screen, label=f"FLOOR 1 // GRID {COLS}×{ROWS}")

        # Update risk map for dashboard stats (uses pathfinder indirectly via reroute check)
        if simulated and fire_count > 0:
            fire_mask = np.zeros((ROWS, COLS), dtype=bool)
            smoke_density = np.zeros((ROWS, COLS), dtype=np.float32)
            temperature_grid = np.full((ROWS, COLS), 20.0, dtype=np.float32)
            heat_grid = np.zeros((ROWS, COLS), dtype=np.float32)
            # Build fire mask from engine matrix
            for r in range(ROWS):
                for c in range(COLS):
                    if engine.get_state(r, c) == 3:
                        fire_mask[r, c] = True
                        heat_grid[r, c] = 0.5
            risk_map.update(fire_mask, heat_grid, smoke_density, temperature_grid)
            danger_level = risk_map.get_danger_level()
            # Check if current path needs reroute
            if current_path:
                risk_grid = risk_map.get_risk_grid()
                if pathfinder.check_reroute(current_path, risk_grid):
                    ui.notify_reroute()
        else:
            danger_level = None

        agent_stats = agent_manager.get_stats()
        ui.draw(screen, {
            "path_len": len(current_path),
            "algorithm": algorithm,
            "start_pos": start_pos,
            "simulated": simulated,
            "fire_count": fire_count,
            "danger_level": danger_level,
            "active_sensors": sensor_system.get_active_count(),
            "agents_total": agent_stats.total,
            "agents_evacuated": agent_stats.evacuated,
            "agents_remaining": agent_stats.remaining,
            "bottleneck_count": agent_stats.bottleneck_count,
        })

        draw_top_bar(screen, win_w, tick)

        if save_notification_timer > 0:
            _draw_save_notification(screen, win_w, win_h,
                                    save_notification_text, save_notification_timer)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def _draw_save_notification(screen: pygame.Surface, win_w: int, win_h: int,
                             text: str, timer: int) -> None:
    """Render a fading notification box in the bottom-right corner."""
    alpha = min(255, timer * 4)
    notif_font = pygame.font.SysFont("Consolas", 16, bold=True)
    notif_text = notif_font.render(text, True, (0, 255, 150))
    notif_x = win_w - notif_text.get_width() - 20
    notif_y = win_h - notif_text.get_height() - 20
    padding = 10
    box_rect = pygame.Rect(
        notif_x - padding,
        notif_y - padding,
        notif_text.get_width() + padding * 2,
        notif_text.get_height() + padding * 2,
    )
    box_surface = pygame.Surface((box_rect.width, box_rect.height))
    box_surface.set_alpha(min(200, alpha))
    box_surface.fill((14, 18, 28))
    screen.blit(box_surface, (box_rect.x, box_rect.y))
    pygame.draw.rect(screen, (0, 255, 150), box_rect, 2, border_radius=5)
    notif_text.set_alpha(alpha)
    screen.blit(notif_text, (notif_x, notif_y))


# ── Tool logic ─────────────────────────────────────────────────────────────────

def apply_tool(cell, tool, engine, start_pos, exit_pos, fire_count, algorithm,
               sensor_system=None, agent_manager=None):
    """Apply the active drawing tool to the given grid cell and return updated state."""
    r, c = cell

    if tool == TOOL_SET_POSITION:
        if (r, c) != exit_pos:
            start_pos = (r, c)
    elif tool == TOOL_SET_EXIT:
        if (r, c) != start_pos:
            exit_pos = (r, c)
    elif tool == TOOL_DRAW_WALL:
        if (r, c) != start_pos and (r, c) != exit_pos:
            engine.add_obstacle(r, c)
    elif tool == TOOL_SET_FIRE:
        if (r, c) != start_pos and (r, c) != exit_pos:
            if engine.get_state(r, c) != 3:
                engine.set_fire(r, c)
                fire_count += 1
    elif tool == TOOL_ERASE:
        if engine.get_state(r, c) == 3:
            fire_count = max(0, fire_count - 1)
        # Also remove sensor if present
        if sensor_system is not None:
            sensor_system.remove_sensor(r, c)
        engine.erase_cell(r, c)
    elif tool == TOOL_SET_SENSOR:
        if (r, c) != start_pos and (r, c) != exit_pos:
            if sensor_system is not None:
                # Toggle: if sensor exists at this cell, remove it; otherwise add smoke sensor
                positions = sensor_system.get_sensor_positions()
                existing = [(sr, sc) for sr, sc, _st, _tr in positions if sr == r and sc == c]
                if existing:
                    sensor_system.remove_sensor(r, c)
                else:
                    sensor_system.add_sensor(SensorType.SMOKE, r, c)
    elif tool == TOOL_SPAWN_AGENT:
        if (r, c) != start_pos and (r, c) != exit_pos:
            if agent_manager is not None:
                # Spawn a single agent at the clicked position
                agent_manager.spawn_agents([(r, c)])

    return start_pos, exit_pos, fire_count, recalc(engine, start_pos, exit_pos, algorithm)


if __name__ == "__main__":
    main()
