"""Unit tests for the core module: CellState, SimulationConfig, SimulationClock.

Requirements: 12.2, 15.3
"""

from enum import IntEnum

from smart_evacuation.core.types import CellState
from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.core.clock import SimulationClock


# --- CellState enum tests ---


class TestCellState:
    """Tests for CellState IntEnum values and behavior."""

    def test_walkable_value(self):
        assert CellState.WALKABLE == 0

    def test_obstacle_value(self):
        assert CellState.OBSTACLE == 1

    def test_exit_value(self):
        assert CellState.EXIT == 2

    def test_fire_value(self):
        assert CellState.FIRE == 3

    def test_stairwell_value(self):
        assert CellState.STAIRWELL == 4

    def test_elevator_value(self):
        assert CellState.ELEVATOR == 5

    def test_sensor_value(self):
        assert CellState.SENSOR == 6

    def test_is_intenum(self):
        """CellState is an IntEnum and can be used as an int."""
        assert issubclass(CellState, IntEnum)

    def test_usable_as_int(self):
        """CellState values can be used in integer arithmetic."""
        result = CellState.FIRE + 1
        assert result == 4
        assert isinstance(CellState.WALKABLE + 0, int)

    def test_all_members_count(self):
        """CellState has exactly 7 members."""
        assert len(CellState) == 7


# --- SimulationConfig tests ---


class TestSimulationConfig:
    """Tests for SimulationConfig defaults and validation."""

    def test_default_rows(self):
        config = SimulationConfig()
        assert config.rows == 25

    def test_default_cols(self):
        config = SimulationConfig()
        assert config.cols == 40

    def test_default_fire_spread_speed(self):
        config = SimulationConfig()
        assert config.fire_spread_speed == 3

    def test_default_fire_burn_probability(self):
        config = SimulationConfig()
        assert config.fire_burn_probability == 0.3

    def test_default_fire_max_heat(self):
        config = SimulationConfig()
        assert config.fire_max_heat == 1.0

    def test_default_agent_max_count(self):
        config = SimulationConfig()
        assert config.agent_max_count == 200

    def test_default_path_cache_enabled(self):
        config = SimulationConfig()
        assert config.path_cache_enabled is True

    def test_default_simulation_fps(self):
        config = SimulationConfig()
        assert config.simulation_fps == 10

    def test_validate_returns_empty_for_defaults(self):
        """Default config should produce no validation warnings."""
        config = SimulationConfig()
        warnings = config.validate()
        assert warnings == []

    def test_validate_warns_for_rows_zero(self):
        """rows=0 is out of range [5, 200] and should produce a warning."""
        config = SimulationConfig(rows=0)
        warnings = config.validate()
        assert len(warnings) >= 1
        assert any("rows" in w for w in warnings)

    def test_validate_warns_for_fire_burn_probability_above_one(self):
        """fire_burn_probability=2.0 is out of range [0.0, 1.0]."""
        config = SimulationConfig(fire_burn_probability=2.0)
        warnings = config.validate()
        assert len(warnings) >= 1
        assert any("fire_burn_probability" in w for w in warnings)

    def test_validate_warns_for_negative_fire_burn_probability(self):
        """fire_burn_probability=-0.1 is out of range."""
        config = SimulationConfig(fire_burn_probability=-0.1)
        warnings = config.validate()
        assert any("fire_burn_probability" in w for w in warnings)

    def test_validate_warns_for_cols_too_large(self):
        """cols=500 exceeds the valid range [5, 200]."""
        config = SimulationConfig(cols=500)
        warnings = config.validate()
        assert any("cols" in w for w in warnings)

    def test_validate_warning_contains_parameter_name(self):
        """Each warning message should contain the parameter name."""
        config = SimulationConfig(rows=0, fire_burn_probability=2.0, agent_max_count=0)
        warnings = config.validate()
        assert any("rows" in w for w in warnings)
        assert any("fire_burn_probability" in w for w in warnings)
        assert any("agent_max_count" in w for w in warnings)

    def test_validate_multiple_invalid_params(self):
        """Multiple out-of-range params produce multiple warnings."""
        config = SimulationConfig(rows=0, cols=0, fire_spread_speed=0)
        warnings = config.validate()
        assert len(warnings) >= 3


# --- SimulationClock tests ---


class TestSimulationClock:
    """Tests for SimulationClock tick/pause/resume/reset behavior."""

    def test_initial_step_is_zero(self):
        clock = SimulationClock()
        assert clock.current_step == 0

    def test_initial_not_paused(self):
        clock = SimulationClock()
        assert clock.is_paused is False

    def test_tick_advances_step(self):
        clock = SimulationClock()
        result = clock.tick()
        assert result is True
        assert clock.current_step == 1

    def test_tick_returns_true_when_not_paused(self):
        clock = SimulationClock()
        assert clock.tick() is True

    def test_pause_stops_advancement(self):
        """After pause(), tick() should return False and not advance."""
        clock = SimulationClock()
        clock.pause()
        result = clock.tick()
        assert result is False
        assert clock.current_step == 0

    def test_resume_allows_advancement(self):
        """After resume(), tick() should advance again."""
        clock = SimulationClock()
        clock.pause()
        clock.resume()
        result = clock.tick()
        assert result is True
        assert clock.current_step == 1

    def test_reset_returns_to_zero(self):
        """reset() sets step back to 0."""
        clock = SimulationClock()
        clock.tick()
        clock.tick()
        clock.tick()
        assert clock.current_step == 3
        clock.reset()
        assert clock.current_step == 0

    def test_reset_unpauses(self):
        """reset() also unpauses the clock."""
        clock = SimulationClock()
        clock.pause()
        assert clock.is_paused is True
        clock.reset()
        assert clock.is_paused is False

    def test_multiple_ticks_advance_correctly(self):
        """Multiple ticks should increment step sequentially."""
        clock = SimulationClock()
        for i in range(10):
            clock.tick()
        assert clock.current_step == 10

    def test_pause_resume_preserves_step(self):
        """Pausing and resuming should not lose the current step."""
        clock = SimulationClock()
        clock.tick()
        clock.tick()
        assert clock.current_step == 2
        clock.pause()
        clock.tick()  # Should not advance
        assert clock.current_step == 2
        clock.resume()
        clock.tick()
        assert clock.current_step == 3
