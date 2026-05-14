"""Unit tests for the FirePropagationModule."""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.simulation.fire_propagation import FirePropagationModule


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config for testing."""
    return SimulationConfig()


@pytest.fixture
def small_config() -> SimulationConfig:
    """Config with spread_speed=1 and burn_probability=1.0 for deterministic tests."""
    return SimulationConfig(
        fire_spread_speed=1,
        fire_burn_probability=1.0,
        fire_max_heat=1.0,
        fire_heat_increment=0.1,
    )


class TestFirePropagationInitialize:
    """Tests for FirePropagationModule.initialize()."""

    def test_initialize_creates_correct_grid_shapes(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(10, 15, [])

        assert module.get_heat_grid().shape == (10, 15)
        assert module.get_fire_mask().shape == (10, 15)

    def test_initialize_seeds_initial_fires(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(1, 1), (3, 3)])

        fire_mask = module.get_fire_mask()
        assert fire_mask[1, 1] is np.True_
        assert fire_mask[3, 3] is np.True_
        assert fire_mask.sum() == 2

    def test_initialize_sets_initial_heat(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])

        heat_grid = module.get_heat_grid()
        assert heat_grid[2, 2] == config.fire_heat_increment

    def test_initialize_ignores_out_of_bounds(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(-1, 0), (5, 5), (2, 2)])

        fire_mask = module.get_fire_mask()
        assert fire_mask.sum() == 1
        assert fire_mask[2, 2] is np.True_

    def test_initialize_resets_step_counter(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(0, 0)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)
        module.step(obstacle_mask)  # step_counter becomes 1

        # Re-initialize should reset
        module.initialize(5, 5, [(1, 1)])
        assert module._step_counter == 0


class TestFirePropagationStep:
    """Tests for FirePropagationModule.step()."""

    def test_step_increments_heat(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        initial_heat = module.get_heat_grid()[2, 2]
        module.step(obstacle_mask)
        new_heat = module.get_heat_grid()[2, 2]

        assert new_heat == initial_heat + config.fire_heat_increment

    def test_step_caps_heat_at_max(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        # Step many times to exceed max_heat
        for _ in range(100):
            module.step(obstacle_mask)

        heat_grid = module.get_heat_grid()
        assert heat_grid[2, 2] <= config.fire_max_heat

    def test_step_spreads_fire_at_spread_speed(self, small_config: SimulationConfig):
        """With spread_speed=1 and probability=1.0, fire spreads every step."""
        module = FirePropagationModule(small_config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        module.step(obstacle_mask)

        fire_mask = module.get_fire_mask()
        # All 4-connected neighbors should be on fire
        assert fire_mask[1, 2] is np.True_  # up
        assert fire_mask[3, 2] is np.True_  # down
        assert fire_mask[2, 1] is np.True_  # left
        assert fire_mask[2, 3] is np.True_  # right

    def test_step_does_not_spread_before_spread_speed(self, config: SimulationConfig):
        """With default spread_speed=3, no spread on steps 1 and 2."""
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        # Steps 1 and 2 should not spread
        module.step(obstacle_mask)
        assert module.get_fire_mask().sum() == 1
        module.step(obstacle_mask)
        assert module.get_fire_mask().sum() == 1

    def test_step_does_not_spread_into_obstacles(self, small_config: SimulationConfig):
        """Fire should not spread into obstacle cells."""
        module = FirePropagationModule(small_config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)
        obstacle_mask[1, 2] = True  # obstacle above fire
        obstacle_mask[2, 3] = True  # obstacle to the right

        module.step(obstacle_mask)

        fire_mask = module.get_fire_mask()
        assert fire_mask[1, 2] is np.False_  # obstacle, no fire
        assert fire_mask[2, 3] is np.False_  # obstacle, no fire
        assert fire_mask[3, 2] is np.True_   # walkable, fire spreads
        assert fire_mask[2, 1] is np.True_   # walkable, fire spreads

    def test_no_spread_with_zero_probability(self):
        """With burn_probability=0.0, fire never spreads."""
        config = SimulationConfig(
            fire_spread_speed=1,
            fire_burn_probability=0.0,
        )
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        for _ in range(20):
            module.step(obstacle_mask)

        # Only the original fire cell should remain
        assert module.get_fire_mask().sum() == 1

    def test_fire_spreads_only_4_connected(self, small_config: SimulationConfig):
        """Fire should not spread diagonally."""
        module = FirePropagationModule(small_config)
        module.initialize(5, 5, [(2, 2)])
        obstacle_mask = np.zeros((5, 5), dtype=bool)

        module.step(obstacle_mask)

        fire_mask = module.get_fire_mask()
        # Diagonal cells should NOT be on fire
        assert fire_mask[1, 1] is np.False_
        assert fire_mask[1, 3] is np.False_
        assert fire_mask[3, 1] is np.False_
        assert fire_mask[3, 3] is np.False_


class TestFirePropagationAddRemove:
    """Tests for add_fire() and remove_fire()."""

    def test_add_fire_ignites_cell(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [])

        module.add_fire(3, 3)

        assert module.get_fire_mask()[3, 3] is np.True_
        assert module.get_heat_grid()[3, 3] == config.fire_heat_increment

    def test_add_fire_out_of_bounds_is_noop(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [])

        module.add_fire(-1, 0)
        module.add_fire(5, 5)

        assert module.get_fire_mask().sum() == 0

    def test_remove_fire_extinguishes_cell(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])

        module.remove_fire(2, 2)

        assert module.get_fire_mask()[2, 2] is np.False_
        assert module.get_heat_grid()[2, 2] == 0.0

    def test_remove_fire_out_of_bounds_is_noop(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])

        module.remove_fire(-1, 0)
        module.remove_fire(5, 5)

        # Original fire should still be there
        assert module.get_fire_mask()[2, 2] is np.True_


class TestFirePropagationGetters:
    """Tests for get_heat_grid() and get_fire_mask() returning copies."""

    def test_get_heat_grid_returns_copy(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])

        grid = module.get_heat_grid()
        grid[2, 2] = 999.0

        # Internal state should not be modified
        assert module.get_heat_grid()[2, 2] != 999.0

    def test_get_fire_mask_returns_copy(self, config: SimulationConfig):
        module = FirePropagationModule(config)
        module.initialize(5, 5, [(2, 2)])

        mask = module.get_fire_mask()
        mask[0, 0] = True

        # Internal state should not be modified
        assert module.get_fire_mask()[0, 0] is np.False_
