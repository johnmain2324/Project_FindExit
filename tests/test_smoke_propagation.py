"""Unit tests for the SmokePropagationModule."""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.simulation.smoke_propagation import SmokePropagationModule


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config."""
    return SimulationConfig()


@pytest.fixture
def smoke_module(config: SimulationConfig) -> SmokePropagationModule:
    """Initialized smoke module with 10x10 grid."""
    module = SmokePropagationModule(config)
    module.initialize(10, 10)
    return module


class TestInitialize:
    """Tests for SmokePropagationModule.initialize()."""

    def test_grids_are_zeros_after_init(self, smoke_module: SmokePropagationModule) -> None:
        """All grids should be zero after initialization."""
        assert np.all(smoke_module.get_density_grid() == 0.0)
        assert np.all(smoke_module.get_temperature_grid() == 0.0)
        assert np.all(smoke_module.get_danger_grid() == 0.0)

    def test_grid_shapes(self, smoke_module: SmokePropagationModule) -> None:
        """Grids should have correct shape."""
        assert smoke_module.get_density_grid().shape == (10, 10)
        assert smoke_module.get_temperature_grid().shape == (10, 10)
        assert smoke_module.get_danger_grid().shape == (10, 10)

    def test_grid_dtypes(self, smoke_module: SmokePropagationModule) -> None:
        """Grids should be float32."""
        assert smoke_module.get_density_grid().dtype == np.float32
        assert smoke_module.get_temperature_grid().dtype == np.float32
        assert smoke_module.get_danger_grid().dtype == np.float32


class TestStep:
    """Tests for SmokePropagationModule.step()."""

    def test_no_fire_no_smoke(self, smoke_module: SmokePropagationModule) -> None:
        """With no fire, smoke grids remain zero."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        assert np.all(smoke_module.get_density_grid() == 0.0)
        assert np.all(smoke_module.get_temperature_grid() == 0.0)
        assert np.all(smoke_module.get_danger_grid() == 0.0)

    def test_single_fire_generates_smoke(self, smoke_module: SmokePropagationModule) -> None:
        """A single fire cell should generate smoke in adjacent cells."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 0.5
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        # Step enough times to trigger propagation
        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        density = smoke_module.get_density_grid()
        # Fire cell should have density 1.0
        assert density[5, 5] == 1.0
        # Adjacent cells should have some smoke
        assert density[5, 4] > 0.0
        assert density[5, 6] > 0.0
        assert density[4, 5] > 0.0
        assert density[6, 5] > 0.0

    def test_smoke_does_not_spread_through_obstacles(
        self, smoke_module: SmokePropagationModule
    ) -> None:
        """Smoke should not spread through obstacle cells."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)
        # Wall surrounding fire on 3 sides
        obstacle_mask[4, 5] = True
        obstacle_mask[5, 4] = True
        obstacle_mask[6, 5] = True

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        density = smoke_module.get_density_grid()
        # Obstacle cells should have zero density
        assert density[4, 5] == 0.0
        assert density[5, 4] == 0.0
        assert density[6, 5] == 0.0
        # Open direction should have smoke
        assert density[5, 6] > 0.0

    def test_density_decays_with_distance(self, smoke_module: SmokePropagationModule) -> None:
        """Smoke density should decrease with Manhattan distance from fire."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        density = smoke_module.get_density_grid()
        # Density at source
        assert density[5, 5] == 1.0
        # Density at distance 1 should be less
        assert density[5, 6] < density[5, 5]
        # Density at distance 2 should be less than distance 1
        assert density[5, 7] < density[5, 6]

    def test_danger_score_is_weighted_combination(
        self, smoke_module: SmokePropagationModule
    ) -> None:
        """Danger score should be 0.6*density + 0.4*normalized_temp."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        density = smoke_module.get_density_grid()
        temperature = smoke_module.get_temperature_grid()
        danger = smoke_module.get_danger_grid()

        # Check at fire source
        expected_danger = 0.6 * density[5, 5] + 0.4 * min(
            temperature[5, 5] / 1000.0, 1.0
        )
        assert abs(danger[5, 5] - expected_danger) < 1e-5

    def test_spread_rate_multiplier_effect(self) -> None:
        """Higher spread_rate_multiplier means smoke evaluates more frequently."""
        # With default config: fire_spread_speed=3, smoke_spread_rate_multiplier=2.0
        # effective_interval = max(1, 3 // 2) = 1
        # So smoke evaluates every step
        config = SimulationConfig(fire_spread_speed=6, smoke_spread_rate_multiplier=2.0)
        module = SmokePropagationModule(config)
        module.initialize(10, 10)

        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        # effective_interval = max(1, 6 // 2) = 3
        # Step 1: no propagation
        module.step(fire_mask, heat_grid, obstacle_mask)
        assert np.all(module.get_density_grid() == 0.0)

        # Step 2: no propagation
        module.step(fire_mask, heat_grid, obstacle_mask)
        assert np.all(module.get_density_grid() == 0.0)

        # Step 3: propagation happens
        module.step(fire_mask, heat_grid, obstacle_mask)
        assert module.get_density_grid()[5, 5] == 1.0

    def test_density_clamped_to_0_1(self, smoke_module: SmokePropagationModule) -> None:
        """Density values should always be in [0.0, 1.0]."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        density = smoke_module.get_density_grid()
        assert np.all(density >= 0.0)
        assert np.all(density <= 1.0)

    def test_danger_clamped_to_0_1(self, smoke_module: SmokePropagationModule) -> None:
        """Danger values should always be in [0.0, 1.0]."""
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[5, 5] = 1.0
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        danger = smoke_module.get_danger_grid()
        assert np.all(danger >= 0.0)
        assert np.all(danger <= 1.0)


class TestGetMethods:
    """Tests for get_*() methods returning copies."""

    def test_get_density_returns_copy(self, smoke_module: SmokePropagationModule) -> None:
        """Modifying returned grid should not affect internal state."""
        grid = smoke_module.get_density_grid()
        grid[0, 0] = 999.0
        assert smoke_module.get_density_grid()[0, 0] == 0.0

    def test_get_temperature_returns_copy(self, smoke_module: SmokePropagationModule) -> None:
        """Modifying returned grid should not affect internal state."""
        grid = smoke_module.get_temperature_grid()
        grid[0, 0] = 999.0
        assert smoke_module.get_temperature_grid()[0, 0] == 0.0

    def test_get_danger_returns_copy(self, smoke_module: SmokePropagationModule) -> None:
        """Modifying returned grid should not affect internal state."""
        grid = smoke_module.get_danger_grid()
        grid[0, 0] = 999.0
        assert smoke_module.get_danger_grid()[0, 0] == 0.0


class TestMultipleFires:
    """Tests for smoke propagation with multiple fire sources."""

    def test_multiple_fires_produce_smoke(self, config: SimulationConfig) -> None:
        """Multiple fire cells should all generate smoke."""
        module = SmokePropagationModule(config)
        module.initialize(10, 10)

        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[2, 2] = True
        fire_mask[7, 7] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        heat_grid[2, 2] = 0.5
        heat_grid[7, 7] = 0.8
        obstacle_mask = np.zeros((10, 10), dtype=bool)

        module.step(fire_mask, heat_grid, obstacle_mask)

        density = module.get_density_grid()
        assert density[2, 2] == 1.0
        assert density[7, 7] == 1.0
        # Adjacent cells should have smoke from respective fires
        assert density[2, 3] > 0.0
        assert density[7, 8] > 0.0

    def test_obstacle_blocks_smoke_between_fires(self, config: SimulationConfig) -> None:
        """Obstacle wall should block smoke from reaching the other side."""
        module = SmokePropagationModule(config)
        module.initialize(5, 10)

        fire_mask = np.zeros((5, 10), dtype=bool)
        fire_mask[2, 0] = True
        heat_grid = np.zeros((5, 10), dtype=np.float32)
        heat_grid[2, 0] = 1.0
        # Full wall at column 2
        obstacle_mask = np.zeros((5, 10), dtype=bool)
        obstacle_mask[:, 2] = True

        module.step(fire_mask, heat_grid, obstacle_mask)

        density = module.get_density_grid()
        # Smoke should reach column 1 but not beyond the wall
        assert density[2, 1] > 0.0
        # Cells beyond the wall should have no smoke
        assert density[2, 3] == 0.0
        assert density[2, 5] == 0.0
