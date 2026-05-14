"""Property-based tests for multi-floor building support.

Tests Properties 18 and 19 from the design document:
- Property 18: Floor state isolation
- Property 19: Elevators disabled during emergency
"""

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.core.building import Floor, BuildingManager


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

@st.composite
def grid_strategy(draw: st.DrawFn) -> np.ndarray:
    """Generate a small grid with walkable and obstacle cells."""
    rows = draw(st.integers(min_value=5, max_value=15))
    cols = draw(st.integers(min_value=5, max_value=15))
    # 0 = walkable, 1 = obstacle
    grid = draw(
        st.lists(
            st.lists(
                st.integers(min_value=0, max_value=1),
                min_size=cols,
                max_size=cols,
            ),
            min_size=rows,
            max_size=rows,
        )
    )
    return np.array(grid, dtype=np.int8)


@st.composite
def building_with_floors_strategy(draw: st.DrawFn) -> tuple[BuildingManager, int, int]:
    """Generate a BuildingManager with 2-4 floors of the same dimensions."""
    config = SimulationConfig(rows=10, cols=10)
    num_floors = draw(st.integers(min_value=2, max_value=4))
    rows = draw(st.integers(min_value=5, max_value=10))
    cols = draw(st.integers(min_value=5, max_value=10))

    config = SimulationConfig(rows=rows, cols=cols)
    manager = BuildingManager(config)

    for level in range(num_floors):
        grid = np.zeros((rows, cols), dtype=np.int8)
        # Add some random obstacles
        num_obstacles = draw(st.integers(min_value=0, max_value=min(5, rows * cols // 4)))
        for _ in range(num_obstacles):
            r = draw(st.integers(min_value=0, max_value=rows - 1))
            c = draw(st.integers(min_value=0, max_value=cols - 1))
            grid[r, c] = 1

        # Add stairwells
        num_stairwells = draw(st.integers(min_value=1, max_value=3))
        stairwells = []
        for _ in range(num_stairwells):
            r = draw(st.integers(min_value=0, max_value=rows - 1))
            c = draw(st.integers(min_value=0, max_value=cols - 1))
            stairwells.append((r, c))
            grid[r, c] = 4  # STAIRWELL

        # Add elevators
        num_elevators = draw(st.integers(min_value=0, max_value=2))
        elevators = []
        for _ in range(num_elevators):
            r = draw(st.integers(min_value=0, max_value=rows - 1))
            c = draw(st.integers(min_value=0, max_value=cols - 1))
            elevators.append((r, c))
            grid[r, c] = 5  # ELEVATOR

        manager.add_floor(level, grid, stairwells=stairwells, elevators=elevators)

    return manager, rows, cols


# ---------------------------------------------------------------------------
# Property 18: Floor state isolation
# ---------------------------------------------------------------------------


class TestFloorStateIsolation:
    """Property 18: Modifying fire, smoke, or risk state on one floor does not
    change state on any other floor.

    **Validates: Requirements 8.1**
    """

    @given(data=st.data())
    @settings(max_examples=50, deadline=None)
    def test_fire_state_isolation(self, data: st.DataObject) -> None:
        """Modifying fire on one floor does not affect other floors.

        **Validates: Requirements 8.1**
        """
        config = SimulationConfig(rows=8, cols=8)
        manager = BuildingManager(config)

        # Create two floors
        grid0 = np.zeros((8, 8), dtype=np.int8)
        grid1 = np.zeros((8, 8), dtype=np.int8)
        manager.add_floor(0, grid0)
        manager.add_floor(1, grid1)

        floor0 = manager.get_floor(0)
        floor1 = manager.get_floor(1)

        # Record initial state of floor 1
        initial_fire_mask_1 = floor1.fire_module.get_fire_mask().copy()
        initial_heat_grid_1 = floor1.fire_module.get_heat_grid().copy()

        # Add fire to floor 0
        fire_row = data.draw(st.integers(min_value=0, max_value=7))
        fire_col = data.draw(st.integers(min_value=0, max_value=7))
        floor0.fire_module.add_fire(fire_row, fire_col)

        # Step fire on floor 0
        obstacle_mask = grid0 == 1
        num_steps = data.draw(st.integers(min_value=1, max_value=5))
        for _ in range(num_steps):
            floor0.fire_module.step(obstacle_mask)

        # Verify floor 1 fire state is unchanged
        assert np.array_equal(
            floor1.fire_module.get_fire_mask(), initial_fire_mask_1
        ), "Fire on floor 0 affected floor 1 fire mask"
        assert np.array_equal(
            floor1.fire_module.get_heat_grid(), initial_heat_grid_1
        ), "Fire on floor 0 affected floor 1 heat grid"

    @given(data=st.data())
    @settings(max_examples=50, deadline=None)
    def test_smoke_state_isolation(self, data: st.DataObject) -> None:
        """Modifying smoke on one floor does not affect other floors.

        **Validates: Requirements 8.1**
        """
        config = SimulationConfig(rows=8, cols=8)
        manager = BuildingManager(config)

        grid0 = np.zeros((8, 8), dtype=np.int8)
        grid1 = np.zeros((8, 8), dtype=np.int8)
        manager.add_floor(0, grid0)
        manager.add_floor(1, grid1)

        floor0 = manager.get_floor(0)
        floor1 = manager.get_floor(1)

        # Record initial smoke state of floor 1
        initial_density_1 = floor1.smoke_module.get_density_grid().copy()
        initial_temp_1 = floor1.smoke_module.get_temperature_grid().copy()

        # Add fire to floor 0 and propagate smoke
        fire_row = data.draw(st.integers(min_value=0, max_value=7))
        fire_col = data.draw(st.integers(min_value=0, max_value=7))
        floor0.fire_module.add_fire(fire_row, fire_col)

        obstacle_mask = grid0 == 1
        fire_mask = floor0.fire_module.get_fire_mask()
        heat_grid = floor0.fire_module.get_heat_grid()

        num_steps = data.draw(st.integers(min_value=1, max_value=5))
        for _ in range(num_steps):
            floor0.smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        # Verify floor 1 smoke state is unchanged
        assert np.array_equal(
            floor1.smoke_module.get_density_grid(), initial_density_1
        ), "Smoke on floor 0 affected floor 1 density"
        assert np.array_equal(
            floor1.smoke_module.get_temperature_grid(), initial_temp_1
        ), "Smoke on floor 0 affected floor 1 temperature"

    @given(data=st.data())
    @settings(max_examples=50, deadline=None)
    def test_risk_state_isolation(self, data: st.DataObject) -> None:
        """Modifying risk on one floor does not affect other floors.

        **Validates: Requirements 8.1**
        """
        config = SimulationConfig(rows=8, cols=8)
        manager = BuildingManager(config)

        grid0 = np.zeros((8, 8), dtype=np.int8)
        grid1 = np.zeros((8, 8), dtype=np.int8)
        manager.add_floor(0, grid0)
        manager.add_floor(1, grid1)

        floor0 = manager.get_floor(0)
        floor1 = manager.get_floor(1)

        # Record initial risk state of floor 1
        initial_risk_1 = floor1.risk_map.get_risk_grid().copy()

        # Update risk on floor 0 with fire data
        fire_row = data.draw(st.integers(min_value=0, max_value=7))
        fire_col = data.draw(st.integers(min_value=0, max_value=7))
        floor0.fire_module.add_fire(fire_row, fire_col)

        fire_mask = floor0.fire_module.get_fire_mask()
        heat_grid = floor0.fire_module.get_heat_grid()
        smoke_density = floor0.smoke_module.get_density_grid()
        temp_grid = floor0.smoke_module.get_temperature_grid()

        floor0.risk_map.update(fire_mask, heat_grid, smoke_density, temp_grid)

        # Verify floor 1 risk state is unchanged
        assert np.array_equal(
            floor1.risk_map.get_risk_grid(), initial_risk_1
        ), "Risk update on floor 0 affected floor 1 risk grid"


# ---------------------------------------------------------------------------
# Property 19: Elevators disabled during emergency
# ---------------------------------------------------------------------------


class TestElevatorsDisabledDuringEmergency:
    """Property 19: When fire emergency is active, elevator cells are not
    usable for floor transitions.

    **Validates: Requirements 8.3**
    """

    @given(data=st.data())
    @settings(max_examples=50, deadline=None)
    def test_elevators_excluded_during_emergency(self, data: st.DataObject) -> None:
        """When emergency is active, get_transition_cells excludes elevators.

        **Validates: Requirements 8.3**
        """
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)

        # Generate stairwells
        num_stairwells = data.draw(st.integers(min_value=1, max_value=3))
        stairwells = []
        for _ in range(num_stairwells):
            r = data.draw(st.integers(min_value=0, max_value=9))
            c = data.draw(st.integers(min_value=0, max_value=9))
            stairwells.append((r, c))

        # Generate elevators (distinct from stairwells)
        num_elevators = data.draw(st.integers(min_value=1, max_value=3))
        elevators = []
        for _ in range(num_elevators):
            r = data.draw(st.integers(min_value=0, max_value=9))
            c = data.draw(st.integers(min_value=0, max_value=9))
            # Ensure elevator is not at same position as a stairwell
            assume((r, c) not in stairwells)
            elevators.append((r, c))

        manager.add_floor(0, grid, stairwells=stairwells, elevators=elevators)

        # Without emergency: both stairwells and elevators available
        manager.set_emergency(False)
        cells_no_emergency = manager.get_transition_cells(0)
        for elev in elevators:
            assert elev in cells_no_emergency, (
                f"Elevator {elev} should be available when no emergency"
            )

        # With emergency: only stairwells available
        manager.set_emergency(True)
        cells_emergency = manager.get_transition_cells(0)
        for elev in elevators:
            assert elev not in cells_emergency, (
                f"Elevator {elev} should NOT be available during emergency"
            )
        for stair in stairwells:
            assert stair in cells_emergency, (
                f"Stairwell {stair} should still be available during emergency"
            )

    @given(data=st.data())
    @settings(max_examples=50, deadline=None)
    def test_emergency_toggle_restores_elevators(self, data: st.DataObject) -> None:
        """Deactivating emergency restores elevator access.

        **Validates: Requirements 8.3**
        """
        config = SimulationConfig(rows=10, cols=10)
        manager = BuildingManager(config)

        grid = np.zeros((10, 10), dtype=np.int8)

        stairwells = [(0, 0)]
        num_elevators = data.draw(st.integers(min_value=1, max_value=3))
        elevators = []
        for _ in range(num_elevators):
            r = data.draw(st.integers(min_value=1, max_value=9))
            c = data.draw(st.integers(min_value=1, max_value=9))
            elevators.append((r, c))

        manager.add_floor(0, grid, stairwells=stairwells, elevators=elevators)

        # Activate then deactivate emergency
        manager.set_emergency(True)
        cells_during = manager.get_transition_cells(0)
        for elev in elevators:
            assert elev not in cells_during

        manager.set_emergency(False)
        cells_after = manager.get_transition_cells(0)
        for elev in elevators:
            assert elev in cells_after, (
                f"Elevator {elev} should be restored after emergency deactivation"
            )
