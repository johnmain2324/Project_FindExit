"""Unit tests for multi-floor building support.

Tests floor switching, stairwell transitions, BuildingManager operations,
and emergency state management.
"""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.core.building import Floor, BuildingManager


class TestFloorDataclass:
    """Tests for the Floor dataclass."""

    def test_floor_creation(self) -> None:
        """Floor can be created with all required fields."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)
        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid, stairwells=[(0, 0)], elevators=[(5, 5)])

        floor = manager.get_floor(0)
        assert floor.level == 0
        assert floor.grid.shape == (10, 10)
        assert floor.stairwells == [(0, 0)]
        assert floor.elevators == [(5, 5)]

    def test_floor_independent_modules(self) -> None:
        """Each floor has its own independent fire, smoke, risk modules."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid0 = np.zeros((10, 10), dtype=np.int8)
        grid1 = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid0)
        manager.add_floor(1, grid1)

        floor0 = manager.get_floor(0)
        floor1 = manager.get_floor(1)

        # Modules should be different instances
        assert floor0.fire_module is not floor1.fire_module
        assert floor0.smoke_module is not floor1.smoke_module
        assert floor0.risk_map is not floor1.risk_map
        assert floor0.sensor_system is not floor1.sensor_system


class TestBuildingManager:
    """Tests for the BuildingManager class."""

    def test_add_and_get_floor(self) -> None:
        """Can add floors and retrieve them by level."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid)
        manager.add_floor(1, grid)
        manager.add_floor(2, grid)

        assert manager.floor_count == 3
        assert manager.get_floor(0).level == 0
        assert manager.get_floor(1).level == 1
        assert manager.get_floor(2).level == 2

    def test_get_nonexistent_floor_raises(self) -> None:
        """Getting a nonexistent floor raises KeyError."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        with pytest.raises(KeyError):
            manager.get_floor(99)

    def test_set_active_floor(self) -> None:
        """Can switch active floor."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid)
        manager.add_floor(1, grid)

        assert manager.active_floor_level == 0

        manager.set_active_floor(1)
        assert manager.active_floor_level == 1
        assert manager.get_active_floor().level == 1

    def test_set_active_floor_invalid_raises(self) -> None:
        """Setting active floor to nonexistent level raises KeyError."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid)

        with pytest.raises(KeyError):
            manager.set_active_floor(5)

    def test_get_active_floor_empty_raises(self) -> None:
        """Getting active floor with no floors raises KeyError."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        with pytest.raises(KeyError):
            manager.get_active_floor()

    def test_get_floor_levels(self) -> None:
        """get_floor_levels returns sorted list of levels."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(2, grid)
        manager.add_floor(0, grid)
        manager.add_floor(1, grid)

        assert manager.get_floor_levels() == [0, 1, 2]

    def test_emergency_state(self) -> None:
        """Emergency state can be toggled."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        assert manager.emergency_active is False
        manager.set_emergency(True)
        assert manager.emergency_active is True
        manager.set_emergency(False)
        assert manager.emergency_active is False


class TestStairwellTransitions:
    """Tests for stairwell-based floor transitions."""

    def test_transition_cells_no_emergency(self) -> None:
        """Without emergency, both stairwells and elevators are available."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        stairwells = [(0, 0), (9, 9)]
        elevators = [(5, 5)]
        manager.add_floor(0, grid, stairwells=stairwells, elevators=elevators)

        cells = manager.get_transition_cells(0)
        assert (0, 0) in cells
        assert (9, 9) in cells
        assert (5, 5) in cells

    def test_transition_cells_during_emergency(self) -> None:
        """During emergency, only stairwells are available."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        stairwells = [(0, 0), (9, 9)]
        elevators = [(5, 5)]
        manager.add_floor(0, grid, stairwells=stairwells, elevators=elevators)

        manager.set_emergency(True)
        cells = manager.get_transition_cells(0)
        assert (0, 0) in cells
        assert (9, 9) in cells
        assert (5, 5) not in cells

    def test_grid_is_copied(self) -> None:
        """Floor grid is a copy, not a reference to the original."""
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)
        manager.add_floor(0, grid)

        # Modify original grid
        grid[0, 0] = 1

        # Floor grid should be unchanged
        floor = manager.get_floor(0)
        assert floor.grid[0, 0] == 0
