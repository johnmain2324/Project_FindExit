"""Unit tests for the RiskMapSystem."""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.risk.risk_map import RiskMapSystem


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config."""
    return SimulationConfig()


@pytest.fixture
def risk_system(config: SimulationConfig) -> RiskMapSystem:
    """Initialized risk map system with default config."""
    return RiskMapSystem(config)


class TestDangerLevelClassification:
    """Tests for get_danger_level() classification thresholds."""

    def test_safe_level_no_risk(self, risk_system: RiskMapSystem) -> None:
        """With no inputs, danger level should be Safe."""
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        assert risk_system.get_danger_level() == "Safe"

    def test_safe_level_low_risk(self, config: SimulationConfig) -> None:
        """Max risk < 0.25 should be Safe."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        # Low smoke density to produce risk < 0.25
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        smoke_density[5, 5] = 0.5  # 0.3 * 0.5 = 0.15 risk from smoke alone
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        assert system.get_danger_level() == "Safe"

    def test_caution_level(self, config: SimulationConfig) -> None:
        """Max risk in [0.25, 0.5) should be Caution."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        # Smoke density to produce risk in [0.25, 0.5)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        smoke_density[5, 5] = 1.0  # 0.3 * 1.0 = 0.3 risk from smoke
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        level = system.get_danger_level()
        assert level == "Caution", f"Expected Caution, got {level}"

    def test_danger_level(self, config: SimulationConfig) -> None:
        """Max risk in [0.5, 0.75) should be Danger."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        # Smoke + temperature to produce risk in [0.5, 0.75)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        smoke_density[5, 5] = 1.0  # 0.3 * 1.0 = 0.3
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)
        temperature_grid[5, 5] = 1000.0  # 0.2 * 1.0 = 0.2, total = 0.5

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        level = system.get_danger_level()
        assert level == "Danger", f"Expected Danger, got {level}"

    def test_critical_level(self, config: SimulationConfig) -> None:
        """Max risk >= 0.75 should be Critical."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((25, 40), dtype=bool)
        fire_mask[5, 5] = True  # 0.4 * 1.0 = 0.4 from fire proximity
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        smoke_density[5, 5] = 1.0  # 0.3 * 1.0 = 0.3
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)
        temperature_grid[5, 5] = 1000.0  # 0.2 * 1.0 = 0.2, total = 0.9

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        level = system.get_danger_level()
        assert level == "Critical", f"Expected Critical, got {level}"


class TestWeightParameterEffects:
    """Tests for weight parameter effects on risk scores."""

    def test_higher_fire_weight_increases_fire_risk(self) -> None:
        """Increasing fire weight should increase risk for fire-adjacent cells."""
        config_low = SimulationConfig(risk_fire_weight=0.1)
        config_high = SimulationConfig(risk_fire_weight=0.9)

        system_low = RiskMapSystem(config_low)
        system_high = RiskMapSystem(config_high)

        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system_low.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        system_high.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        risk_low = system_low.get_risk_at(5, 5)
        risk_high = system_high.get_risk_at(5, 5)

        assert risk_high > risk_low

    def test_higher_smoke_weight_increases_smoke_risk(self) -> None:
        """Increasing smoke weight should increase risk for smoky cells."""
        config_low = SimulationConfig(risk_smoke_weight=0.1)
        config_high = SimulationConfig(risk_smoke_weight=0.9)

        system_low = RiskMapSystem(config_low)
        system_high = RiskMapSystem(config_high)

        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        smoke_density[5, 5] = 0.8
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system_low.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        system_high.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        risk_low = system_low.get_risk_at(5, 5)
        risk_high = system_high.get_risk_at(5, 5)

        assert risk_high > risk_low

    def test_higher_temp_weight_increases_temp_risk(self) -> None:
        """Increasing temperature weight should increase risk for hot cells."""
        config_low = SimulationConfig(risk_temperature_weight=0.1)
        config_high = SimulationConfig(risk_temperature_weight=0.9)

        system_low = RiskMapSystem(config_low)
        system_high = RiskMapSystem(config_high)

        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)
        temperature_grid[5, 5] = 500.0

        system_low.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        system_high.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        risk_low = system_low.get_risk_at(5, 5)
        risk_high = system_high.get_risk_at(5, 5)

        assert risk_high > risk_low

    def test_zero_weights_produce_zero_risk(self) -> None:
        """With all weights at zero and no sensor boost, risk should be zero."""
        config = SimulationConfig(
            risk_fire_weight=0.0,
            risk_smoke_weight=0.0,
            risk_temperature_weight=0.0,
            risk_movement_weight=0.0,
        )
        system = RiskMapSystem(config)

        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[5, 5] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.full((10, 10), 1.0, dtype=np.float32)
        temperature_grid = np.full((10, 10), 500.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        risk_grid = system.get_risk_grid()

        assert np.allclose(risk_grid, 0.0)


class TestGetRiskAt:
    """Tests for get_risk_at() method."""

    def test_returns_correct_value_at_fire_cell(self, config: SimulationConfig) -> None:
        """get_risk_at() should return the correct risk for a fire cell."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        fire_mask[3, 4] = True
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        risk_at = system.get_risk_at(3, 4)
        risk_grid = system.get_risk_grid()

        assert risk_at == pytest.approx(float(risk_grid[3, 4]), abs=1e-6)

    def test_returns_correct_value_at_empty_cell(self, risk_system: RiskMapSystem) -> None:
        """get_risk_at() should return 0.0 for cells with no risk factors."""
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        assert risk_system.get_risk_at(0, 0) == 0.0

    def test_raises_index_error_out_of_bounds(self, risk_system: RiskMapSystem) -> None:
        """get_risk_at() should raise IndexError for out-of-bounds indices."""
        with pytest.raises(IndexError):
            risk_system.get_risk_at(100, 100)

    def test_returns_float(self, risk_system: RiskMapSystem) -> None:
        """get_risk_at() should return a Python float."""
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        result = risk_system.get_risk_at(0, 0)
        assert isinstance(result, float)


class TestGetRiskGrid:
    """Tests for get_risk_grid() returning a copy."""

    def test_returns_copy(self, risk_system: RiskMapSystem) -> None:
        """Modifying returned grid should not affect internal state."""
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        grid = risk_system.get_risk_grid()
        grid[0, 0] = 999.0

        assert risk_system.get_risk_at(0, 0) == 0.0

    def test_correct_shape(self, risk_system: RiskMapSystem) -> None:
        """Returned grid should have correct shape."""
        grid = risk_system.get_risk_grid()
        assert grid.shape == (25, 40)

    def test_correct_dtype(self, risk_system: RiskMapSystem) -> None:
        """Returned grid should be float32."""
        grid = risk_system.get_risk_grid()
        assert grid.dtype == np.float32


class TestNoFire:
    """Tests with no fire present."""

    def test_no_fire_no_smoke_no_temp_gives_zero_risk(
        self, risk_system: RiskMapSystem
    ) -> None:
        """With no fire, no smoke, and ambient temperature, all risk should be zero."""
        fire_mask = np.zeros((25, 40), dtype=bool)
        heat_grid = np.zeros((25, 40), dtype=np.float32)
        smoke_density = np.zeros((25, 40), dtype=np.float32)
        temperature_grid = np.full((25, 40), 20.0, dtype=np.float32)

        risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        risk_grid = risk_system.get_risk_grid()

        assert np.all(risk_grid == 0.0)

    def test_no_fire_with_smoke_gives_smoke_risk_only(
        self, config: SimulationConfig
    ) -> None:
        """With no fire but smoke present, risk comes only from smoke component."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        smoke_density[5, 5] = 0.8
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)

        # Expected: w_smoke * 0.8 = 0.3 * 0.8 = 0.24
        expected = config.risk_smoke_weight * 0.8
        assert system.get_risk_at(5, 5) == pytest.approx(expected, abs=1e-5)

    def test_no_fire_fire_proximity_is_zero(self, config: SimulationConfig) -> None:
        """With no fire, fire proximity component should contribute zero risk."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system.update(fire_mask, heat_grid, smoke_density, temperature_grid)
        risk_grid = system.get_risk_grid()

        # All zeros since no fire, no smoke, ambient temp
        assert np.all(risk_grid == 0.0)


class TestSensorBoost:
    """Tests for sensor_boost parameter behavior."""

    def test_sensor_boost_none_gives_no_extra_risk(
        self, config: SimulationConfig
    ) -> None:
        """With sensor_boost=None, no additional risk is added."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)

        system.update(
            fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost=None
        )
        risk_grid = system.get_risk_grid()

        assert np.all(risk_grid == 0.0)

    def test_sensor_boost_adds_risk(self, config: SimulationConfig) -> None:
        """Providing sensor_boost should add risk to affected cells."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)
        sensor_boost = np.zeros((10, 10), dtype=np.float32)
        sensor_boost[3, 3] = 0.5

        system.update(
            fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost
        )

        # Cell (3,3) should have risk = 0.5 (from sensor boost alone)
        assert system.get_risk_at(3, 3) == pytest.approx(0.5, abs=1e-5)
        # Other cells should have zero risk
        assert system.get_risk_at(0, 0) == 0.0

    def test_sensor_boost_clamped_to_0_1(self, config: SimulationConfig) -> None:
        """Sensor boost values > 1.0 should be clamped to 1.0."""
        system = RiskMapSystem(config)
        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)
        sensor_boost = np.zeros((10, 10), dtype=np.float32)
        sensor_boost[3, 3] = 5.0  # Exceeds 1.0, should be clamped

        system.update(
            fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost
        )

        # Boost is clamped to 1.0, so risk = 1.0 (clamped)
        assert system.get_risk_at(3, 3) == pytest.approx(1.0, abs=1e-5)

    def test_sensor_boost_vs_none_difference(self, config: SimulationConfig) -> None:
        """Risk with sensor_boost provided should differ from sensor_boost=None."""
        system_no_boost = RiskMapSystem(config)
        system_with_boost = RiskMapSystem(config)

        fire_mask = np.zeros((10, 10), dtype=bool)
        heat_grid = np.zeros((10, 10), dtype=np.float32)
        smoke_density = np.zeros((10, 10), dtype=np.float32)
        smoke_density[5, 5] = 0.5
        temperature_grid = np.full((10, 10), 20.0, dtype=np.float32)
        sensor_boost = np.zeros((10, 10), dtype=np.float32)
        sensor_boost[5, 5] = 0.3

        system_no_boost.update(
            fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost=None
        )
        system_with_boost.update(
            fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost
        )

        risk_no_boost = system_no_boost.get_risk_at(5, 5)
        risk_with_boost = system_with_boost.get_risk_at(5, 5)

        assert risk_with_boost > risk_no_boost
