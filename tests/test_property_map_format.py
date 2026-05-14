"""Property-based tests for map format v2.0.

Tests Property 20 from the design document:
- Property 20: Map format round-trip and v1.0 backward compatibility
"""

import json
import os
import tempfile

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.map_format import MapData, save_map_v2, load_map_v2


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def valid_map_data_strategy(draw: st.DrawFn) -> MapData:
    """Generate valid v2.0 MapData instances."""
    rows = draw(st.integers(min_value=5, max_value=30))
    cols = draw(st.integers(min_value=5, max_value=30))

    # Start and exit positions within bounds
    start_r = draw(st.integers(min_value=0, max_value=rows - 1))
    start_c = draw(st.integers(min_value=0, max_value=cols - 1))
    exit_r = draw(st.integers(min_value=0, max_value=rows - 1))
    exit_c = draw(st.integers(min_value=0, max_value=cols - 1))

    # Obstacles
    num_obstacles = draw(st.integers(min_value=0, max_value=min(10, rows * cols // 4)))
    obstacles = []
    for _ in range(num_obstacles):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        obstacles.append((r, c))

    # Fires
    num_fires = draw(st.integers(min_value=0, max_value=min(5, rows * cols // 4)))
    fires = []
    for _ in range(num_fires):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        fires.append((r, c))

    # Smoke
    num_smoke = draw(st.integers(min_value=0, max_value=min(5, rows * cols // 4)))
    smoke = []
    for _ in range(num_smoke):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        d = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
        smoke.append((r, c, d))

    # Sensors
    num_sensors = draw(st.integers(min_value=0, max_value=3))
    sensors = []
    for _ in range(num_sensors):
        sensor_type = draw(st.sampled_from(["smoke", "heat", "motion"]))
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        sensors.append({"type": sensor_type, "row": r, "col": c})

    # Agents
    num_agents = draw(st.integers(min_value=0, max_value=3))
    agents = []
    for _ in range(num_agents):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        speed = draw(st.floats(min_value=0.1, max_value=5.0, allow_nan=False))
        agents.append({"row": r, "col": c, "speed": round(speed, 2)})

    # Stairwells
    num_stairwells = draw(st.integers(min_value=0, max_value=3))
    stairwells = []
    for _ in range(num_stairwells):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        stairwells.append((r, c))

    # Elevators
    num_elevators = draw(st.integers(min_value=0, max_value=3))
    elevators = []
    for _ in range(num_elevators):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        elevators.append((r, c))

    # Algorithm
    algorithm = draw(st.sampled_from(["A*", "Dijkstra", "BFS"]))

    # Config overrides
    config_overrides = {}
    if draw(st.booleans()):
        config_overrides["fire_spread_speed"] = draw(st.integers(min_value=1, max_value=20))

    floor_count = draw(st.integers(min_value=1, max_value=3))

    return MapData(
        version="2.0",
        rows=rows,
        cols=cols,
        algorithm=algorithm,
        blueprint="",
        start=(start_r, start_c),
        exit=(exit_r, exit_c),
        obstacles=obstacles,
        fires=fires,
        smoke=smoke,
        sensors=sensors,
        agents=agents,
        stairwells=stairwells,
        elevators=elevators,
        floors=[],
        config_overrides=config_overrides,
        floor_count=floor_count,
    )


@st.composite
def v1_map_data_strategy(draw: st.DrawFn) -> dict:
    """Generate valid v1.0 map JSON data (no v2.0 fields)."""
    rows = draw(st.integers(min_value=5, max_value=30))
    cols = draw(st.integers(min_value=5, max_value=30))

    start_r = draw(st.integers(min_value=0, max_value=rows - 1))
    start_c = draw(st.integers(min_value=0, max_value=cols - 1))
    exit_r = draw(st.integers(min_value=0, max_value=rows - 1))
    exit_c = draw(st.integers(min_value=0, max_value=cols - 1))

    num_obstacles = draw(st.integers(min_value=0, max_value=min(10, rows * cols // 4)))
    obstacles = []
    for _ in range(num_obstacles):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        obstacles.append([r, c])

    num_fires = draw(st.integers(min_value=0, max_value=min(5, rows * cols // 4)))
    fires = []
    for _ in range(num_fires):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        fires.append([r, c])

    algorithm = draw(st.sampled_from(["A*", "Dijkstra", "BFS"]))

    return {
        "meta": {
            "version": "1.0",
            "saved_at": "2026-05-07T14:48:38",
            "rows": rows,
            "cols": cols,
            "algorithm": algorithm,
            "blueprint": "",
        },
        "start": [start_r, start_c],
        "exit": [exit_r, exit_c],
        "obstacles": obstacles,
        "fires": fires,
    }


# ---------------------------------------------------------------------------
# Property 20: Map format round-trip and v1.0 backward compatibility
# ---------------------------------------------------------------------------


class TestMapFormatRoundTrip:
    """Property 20: Saving then loading produces equivalent map state.
    v1.0 files load with defaults.

    **Validates: Requirements 8.7, 14.1, 14.5**
    """

    @given(map_data=valid_map_data_strategy())
    @settings(max_examples=50, deadline=None)
    def test_v2_round_trip(self, map_data: MapData) -> None:
        """Saving then loading a v2.0 map produces equivalent state.

        **Validates: Requirements 8.7, 14.1, 14.5**
        """
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            # Save
            result = save_map_v2(map_data, filepath)
            assert result is True, "Save should succeed"

            # Load
            loaded = load_map_v2(filepath)
            assert loaded is not None, "Load should succeed"

            # Verify equivalence
            assert loaded.rows == map_data.rows
            assert loaded.cols == map_data.cols
            assert loaded.algorithm == map_data.algorithm
            assert loaded.start == map_data.start
            assert loaded.exit == map_data.exit
            assert loaded.obstacles == map_data.obstacles
            assert loaded.fires == map_data.fires
            assert loaded.sensors == map_data.sensors
            assert loaded.agents == map_data.agents
            assert loaded.stairwells == map_data.stairwells
            assert loaded.elevators == map_data.elevators
            assert loaded.config_overrides == map_data.config_overrides
            assert loaded.floor_count == map_data.floor_count
            assert loaded.version == "2.0"

            # Smoke comparison with float tolerance
            assert len(loaded.smoke) == len(map_data.smoke)
            for (lr, lc, ld), (mr, mc, md) in zip(loaded.smoke, map_data.smoke):
                assert lr == mr
                assert lc == mc
                assert abs(ld - md) < 1e-6

        finally:
            os.unlink(filepath)

    @given(v1_data=v1_map_data_strategy())
    @settings(max_examples=50, deadline=None)
    def test_v1_backward_compatibility(self, v1_data: dict) -> None:
        """Loading a v1.0 file applies defaults for missing v2.0 fields.

        **Validates: Requirements 8.7, 14.1, 14.5**
        """
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name
            json.dump(v1_data, f, indent=2)

        try:
            loaded = load_map_v2(filepath)
            assert loaded is not None, "v1.0 file should load successfully"

            # Verify v1.0 data is preserved
            meta = v1_data["meta"]
            assert loaded.rows == meta["rows"]
            assert loaded.cols == meta["cols"]
            assert loaded.algorithm == meta["algorithm"]
            assert loaded.version == "1.0"
            assert loaded.start == tuple(v1_data["start"])
            assert loaded.exit == tuple(v1_data["exit"])

            # Obstacles and fires preserved
            expected_obstacles = [(r, c) for r, c in v1_data["obstacles"]]
            assert loaded.obstacles == expected_obstacles

            expected_fires = [(r, c) for r, c in v1_data["fires"]]
            assert loaded.fires == expected_fires

            # v2.0 defaults applied
            assert loaded.smoke == [], "v1.0 should have empty smoke"
            assert loaded.sensors == [], "v1.0 should have empty sensors"
            assert loaded.agents == [], "v1.0 should have empty agents"
            assert loaded.stairwells == [], "v1.0 should have empty stairwells"
            assert loaded.elevators == [], "v1.0 should have empty elevators"
            assert loaded.config_overrides == {}, "v1.0 should have empty config_overrides"
            assert loaded.floor_count == 1, "v1.0 should have single floor"

            # Single floor constructed from top-level data
            assert len(loaded.floors) == 1
            floor_data = loaded.floors[0]
            assert floor_data["level"] == 0

        finally:
            os.unlink(filepath)
