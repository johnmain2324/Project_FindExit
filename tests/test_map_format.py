"""Unit tests for map format v2.0 save/load.

Tests v1.0 file loading with defaults, v2.0 round-trip, and error handling.
"""

import json
import os
import tempfile

import numpy as np
import pytest

from smart_evacuation.core.map_format import MapData, save_map_v2, load_map_v2


class TestSaveMapV2:
    """Tests for save_map_v2 function."""

    def test_save_creates_file(self) -> None:
        """save_map_v2 creates a valid JSON file."""
        map_data = MapData(
            rows=25,
            cols=40,
            start=(0, 0),
            exit=(23, 38),
            obstacles=[(1, 2), (3, 4)],
            fires=[(5, 6)],
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            result = save_map_v2(map_data, filepath)
            assert result is True

            # Verify file is valid JSON
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert data["meta"]["version"] == "2.0"
            assert data["meta"]["rows"] == 25
            assert data["meta"]["cols"] == 40
            assert data["start"] == [0, 0]
            assert data["exit"] == [23, 38]
            assert data["obstacles"] == [[1, 2], [3, 4]]
            assert data["fires"] == [[5, 6]]
        finally:
            os.unlink(filepath)

    def test_save_includes_v2_fields(self) -> None:
        """save_map_v2 includes all v2.0 fields."""
        map_data = MapData(
            rows=10,
            cols=10,
            start=(0, 0),
            exit=(9, 9),
            smoke=[(1, 1, 0.5)],
            sensors=[{"type": "smoke", "row": 2, "col": 3}],
            agents=[{"row": 4, "col": 5, "speed": 1.0}],
            stairwells=[(0, 5)],
            elevators=[(5, 0)],
            config_overrides={"fire_spread_speed": 5},
            floor_count=2,
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            save_map_v2(map_data, filepath)

            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert data["smoke"] == [[1, 1, 0.5]]
            assert data["sensors"] == [{"type": "smoke", "row": 2, "col": 3}]
            assert data["agents"] == [{"row": 4, "col": 5, "speed": 1.0}]
            assert data["stairwells"] == [[0, 5]]
            assert data["elevators"] == [[5, 0]]
            assert data["config_overrides"] == {"fire_spread_speed": 5}
            assert data["meta"]["floor_count"] == 2
        finally:
            os.unlink(filepath)

    def test_save_invalid_path_returns_false(self) -> None:
        """save_map_v2 returns False for invalid file path."""
        map_data = MapData()
        result = save_map_v2(map_data, "/nonexistent/path/that/should/fail/map.json")
        assert result is False


class TestLoadMapV2:
    """Tests for load_map_v2 function."""

    def test_load_v1_file(self) -> None:
        """Loading a v1.0 file applies defaults for missing fields."""
        v1_data = {
            "meta": {
                "version": "1.0",
                "saved_at": "2026-05-07T14:48:38",
                "rows": 25,
                "cols": 40,
                "algorithm": "A*",
                "blueprint": "",
            },
            "start": [2, 2],
            "exit": [23, 38],
            "obstacles": [[0, 2], [0, 3], [1, 3]],
            "fires": [[3, 24], [3, 27]],
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name
            json.dump(v1_data, f)

        try:
            loaded = load_map_v2(filepath)
            assert loaded is not None

            # v1.0 data preserved
            assert loaded.version == "1.0"
            assert loaded.rows == 25
            assert loaded.cols == 40
            assert loaded.algorithm == "A*"
            assert loaded.start == (2, 2)
            assert loaded.exit == (23, 38)
            assert loaded.obstacles == [(0, 2), (0, 3), (1, 3)]
            assert loaded.fires == [(3, 24), (3, 27)]

            # Defaults applied
            assert loaded.smoke == []
            assert loaded.sensors == []
            assert loaded.agents == []
            assert loaded.stairwells == []
            assert loaded.elevators == []
            assert loaded.config_overrides == {}
            assert loaded.floor_count == 1

            # Single floor constructed
            assert len(loaded.floors) == 1
            assert loaded.floors[0]["level"] == 0
        finally:
            os.unlink(filepath)

    def test_load_v2_file(self) -> None:
        """Loading a v2.0 file preserves all fields."""
        map_data = MapData(
            rows=10,
            cols=10,
            start=(1, 1),
            exit=(8, 8),
            obstacles=[(2, 2)],
            fires=[(3, 3)],
            smoke=[(4, 4, 0.7)],
            sensors=[{"type": "heat", "row": 5, "col": 5}],
            stairwells=[(0, 5)],
            elevators=[(9, 5)],
            floor_count=2,
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            save_map_v2(map_data, filepath)
            loaded = load_map_v2(filepath)

            assert loaded is not None
            assert loaded.version == "2.0"
            assert loaded.rows == 10
            assert loaded.cols == 10
            assert loaded.start == (1, 1)
            assert loaded.exit == (8, 8)
            assert loaded.obstacles == [(2, 2)]
            assert loaded.fires == [(3, 3)]
            assert len(loaded.smoke) == 1
            assert loaded.smoke[0][0] == 4
            assert loaded.smoke[0][1] == 4
            assert abs(loaded.smoke[0][2] - 0.7) < 1e-6
            assert loaded.sensors == [{"type": "heat", "row": 5, "col": 5}]
            assert loaded.stairwells == [(0, 5)]
            assert loaded.elevators == [(9, 5)]
            assert loaded.floor_count == 2
        finally:
            os.unlink(filepath)

    def test_load_nonexistent_file_returns_none(self) -> None:
        """Loading a nonexistent file returns None."""
        result = load_map_v2("/nonexistent/path/map.json")
        assert result is None

    def test_load_invalid_json_returns_none(self) -> None:
        """Loading invalid JSON returns None."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name
            f.write("not valid json {{{")

        try:
            result = load_map_v2(filepath)
            assert result is None
        finally:
            os.unlink(filepath)

    def test_load_existing_v1_map_file(self) -> None:
        """Loading an actual existing v1.0 map file works correctly."""
        filepath = "smart_evacuation/data/maps/map_20260507_144838.json"
        if not os.path.exists(filepath):
            pytest.skip("Sample map file not available")

        loaded = load_map_v2(filepath)
        assert loaded is not None
        assert loaded.version == "1.0"
        assert loaded.rows == 25
        assert loaded.cols == 40
        assert len(loaded.obstacles) > 0
        assert len(loaded.fires) > 0
        # Defaults applied
        assert loaded.smoke == []
        assert loaded.sensors == []
        assert loaded.stairwells == []
        assert loaded.elevators == []
        assert loaded.floor_count == 1
