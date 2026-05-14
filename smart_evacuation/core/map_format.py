"""Map format v2.0 with multi-floor support and backward compatibility.

Extends the existing v1.0 map format with optional fields for smoke, sensors,
agents, stairwells, elevators, floors, and config overrides. Loading a v1.0
file applies safe defaults (empty smoke, sensors, single floor).

v2.0 Format:
{
  "meta": {
    "version": "2.0",
    "saved_at": "<ISO-8601>",
    "rows": int,
    "cols": int,
    "algorithm": str,
    "blueprint": str,
    "floor_count": int
  },
  "start": [row, col],
  "exit": [row, col],
  "obstacles": [[r, c], ...],
  "fires": [[r, c], ...],
  "smoke": [[r, c, density], ...],
  "sensors": [{"type": str, "row": int, "col": int}, ...],
  "agents": [{"row": int, "col": int, "speed": float}, ...],
  "stairwells": [[r, c], ...],
  "elevators": [[r, c], ...],
  "floors": [
    {"level": int, "obstacles": [...], "fires": [...], "stairwells": [...], "elevators": [...], "sensors": [...]}
  ],
  "config_overrides": {...}
}
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MapData:
    """Structured representation of map data for save/load operations.

    Attributes
    ----------
    version : str
        Format version ("1.0" or "2.0").
    rows : int
        Grid height.
    cols : int
        Grid width.
    algorithm : str
        Pathfinding algorithm name.
    blueprint : str
        Blueprint file path (may be empty).
    start : tuple[int, int]
        Start position (row, col).
    exit : tuple[int, int]
        Exit position (row, col).
    obstacles : list[tuple[int, int]]
        Obstacle cell positions.
    fires : list[tuple[int, int]]
        Fire cell positions.
    smoke : list[tuple[int, int, float]]
        Smoke cells with density (row, col, density).
    sensors : list[dict[str, Any]]
        Sensor definitions with type, row, col.
    agents : list[dict[str, Any]]
        Agent definitions with row, col, speed.
    stairwells : list[tuple[int, int]]
        Stairwell cell positions.
    elevators : list[tuple[int, int]]
        Elevator cell positions.
    floors : list[dict[str, Any]]
        Per-floor data for multi-floor buildings.
    config_overrides : dict[str, Any]
        Configuration parameter overrides.
    floor_count : int
        Number of floors in the building.
    """

    version: str = "2.0"
    rows: int = 25
    cols: int = 40
    algorithm: str = "A*"
    blueprint: str = ""
    start: tuple[int, int] = (0, 0)
    exit: tuple[int, int] = (23, 38)
    obstacles: list[tuple[int, int]] = field(default_factory=list)
    fires: list[tuple[int, int]] = field(default_factory=list)
    smoke: list[tuple[int, int, float]] = field(default_factory=list)
    sensors: list[dict[str, Any]] = field(default_factory=list)
    agents: list[dict[str, Any]] = field(default_factory=list)
    stairwells: list[tuple[int, int]] = field(default_factory=list)
    elevators: list[tuple[int, int]] = field(default_factory=list)
    floors: list[dict[str, Any]] = field(default_factory=list)
    config_overrides: dict[str, Any] = field(default_factory=dict)
    floor_count: int = 1


def save_map_v2(
    map_data: MapData,
    filepath: str,
) -> bool:
    """Save map data in v2.0 format.

    Parameters
    ----------
    map_data : MapData
        The map data to save.
    filepath : str
        Path to write the JSON file.

    Returns
    -------
    bool
        True on success, False on error.
    """
    try:
        data: dict[str, Any] = {
            "meta": {
                "version": "2.0",
                "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "rows": map_data.rows,
                "cols": map_data.cols,
                "algorithm": map_data.algorithm,
                "blueprint": map_data.blueprint,
                "floor_count": map_data.floor_count,
            },
            "start": list(map_data.start),
            "exit": list(map_data.exit),
            "obstacles": [list(pos) for pos in map_data.obstacles],
            "fires": [list(pos) for pos in map_data.fires],
            "smoke": [[r, c, d] for r, c, d in map_data.smoke],
            "sensors": map_data.sensors,
            "agents": map_data.agents,
            "stairwells": [list(pos) for pos in map_data.stairwells],
            "elevators": [list(pos) for pos in map_data.elevators],
            "floors": map_data.floors,
            "config_overrides": map_data.config_overrides,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return True
    except (OSError, ValueError, TypeError) as e:
        print(f"[MapFormat] Save failed: {e}")
        return False


def load_map_v2(filepath: str) -> MapData | None:
    """Load map data from a JSON file (supports v1.0 and v2.0).

    When loading a v1.0 file (missing v2.0 fields), applies defaults:
    - smoke: empty list
    - sensors: empty list
    - agents: empty list
    - stairwells: empty list
    - elevators: empty list
    - floors: single floor constructed from top-level obstacles/fires
    - config_overrides: empty dict

    Parameters
    ----------
    filepath : str
        Path to the JSON file.

    Returns
    -------
    MapData | None
        Loaded map data, or None on error.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[MapFormat] Load failed: {e}")
        return None

    try:
        meta = data.get("meta", {})
        version = meta.get("version", "1.0")
        rows = meta.get("rows", 25)
        cols = meta.get("cols", 40)
        algorithm = meta.get("algorithm", "A*")
        blueprint = meta.get("blueprint", "")
        floor_count = meta.get("floor_count", 1)

        # Parse start and exit
        start_raw = data.get("start", [0, 0])
        exit_raw = data.get("exit", [rows - 1, cols - 1])
        start = (int(start_raw[0]), int(start_raw[1]))
        exit_pos = (int(exit_raw[0]), int(exit_raw[1]))

        # Parse obstacles and fires
        obstacles = [(int(r), int(c)) for r, c in data.get("obstacles", [])]
        fires = [(int(r), int(c)) for r, c in data.get("fires", [])]

        # v2.0 fields with defaults for v1.0 compatibility
        smoke_raw = data.get("smoke", [])
        smoke = [(int(item[0]), int(item[1]), float(item[2])) for item in smoke_raw]

        sensors = data.get("sensors", [])
        agents = data.get("agents", [])

        stairwells_raw = data.get("stairwells", [])
        stairwells = [(int(r), int(c)) for r, c in stairwells_raw]

        elevators_raw = data.get("elevators", [])
        elevators = [(int(r), int(c)) for r, c in elevators_raw]

        floors = data.get("floors", [])
        config_overrides = data.get("config_overrides", {})

        # For v1.0 files without floors, construct a single floor entry
        if not floors and version == "1.0":
            floors = [
                {
                    "level": 0,
                    "obstacles": [list(pos) for pos in obstacles],
                    "fires": [list(pos) for pos in fires],
                    "stairwells": [],
                    "elevators": [],
                    "sensors": [],
                }
            ]
            floor_count = 1

        return MapData(
            version=version,
            rows=rows,
            cols=cols,
            algorithm=algorithm,
            blueprint=blueprint,
            start=start,
            exit=exit_pos,
            obstacles=obstacles,
            fires=fires,
            smoke=smoke,
            sensors=sensors,
            agents=agents,
            stairwells=stairwells,
            elevators=elevators,
            floors=floors,
            config_overrides=config_overrides,
            floor_count=floor_count,
        )
    except (KeyError, IndexError, ValueError, TypeError) as e:
        print(f"[MapFormat] Parse error: {e}")
        return None
