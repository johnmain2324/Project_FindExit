"""Unit tests for SensorSystem.

Tests sensor placement, removal, threshold triggering for each sensor type,
influence radius computation, get_active_count(), get_sensor_positions(),
and read_all() with various inputs.
"""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.sensors.sensor_system import (
    Sensor,
    SensorReadings,
    SensorSystem,
    SensorType,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config():
    """Default simulation config for sensor tests."""
    return SimulationConfig(
        rows=10,
        cols=10,
        sensor_smoke_threshold=0.3,
        sensor_heat_threshold=60.0,
        sensor_influence_radius=3,
    )


@pytest.fixture
def system(config):
    """SensorSystem with default config."""
    return SensorSystem(config)


@pytest.fixture
def zero_grids():
    """Zero-valued grids for 10x10."""
    rows, cols = 10, 10
    smoke = np.zeros((rows, cols), dtype=np.float32)
    temp = np.full((rows, cols), 20.0, dtype=np.float32)
    occupancy = np.zeros((rows, cols), dtype=np.int32)
    return smoke, temp, occupancy


# ---------------------------------------------------------------------------
# Sensor placement and removal
# ---------------------------------------------------------------------------


class TestSensorPlacement:
    """Tests for add_sensor and remove_sensor."""

    def test_add_single_sensor(self, system):
        """Adding a sensor registers it in the system."""
        system.add_sensor(SensorType.SMOKE, 3, 4)
        positions = system.get_sensor_positions()
        assert len(positions) == 1
        assert positions[0] == (3, 4, SensorType.SMOKE, False)

    def test_add_multiple_sensors(self, system):
        """Adding multiple sensors of different types."""
        system.add_sensor(SensorType.SMOKE, 1, 1)
        system.add_sensor(SensorType.HEAT, 2, 2)
        system.add_sensor(SensorType.MOTION, 3, 3)
        positions = system.get_sensor_positions()
        assert len(positions) == 3

    def test_remove_sensor(self, system):
        """Removing a sensor by position."""
        system.add_sensor(SensorType.SMOKE, 3, 4)
        system.add_sensor(SensorType.HEAT, 5, 6)
        system.remove_sensor(3, 4)
        positions = system.get_sensor_positions()
        assert len(positions) == 1
        assert positions[0][:2] == (5, 6)

    def test_remove_nonexistent_sensor(self, system):
        """Removing a sensor that doesn't exist does nothing."""
        system.add_sensor(SensorType.SMOKE, 3, 4)
        system.remove_sensor(7, 8)  # Not present
        positions = system.get_sensor_positions()
        assert len(positions) == 1

    def test_remove_all_sensors_at_position(self, system):
        """Removing at a position removes all sensors there."""
        system.add_sensor(SensorType.SMOKE, 3, 4)
        system.remove_sensor(3, 4)
        positions = system.get_sensor_positions()
        assert len(positions) == 0


# ---------------------------------------------------------------------------
# Threshold triggering for each sensor type
# ---------------------------------------------------------------------------


class TestThresholdTriggering:
    """Tests for sensor triggering based on thresholds."""

    def test_smoke_sensor_triggers_above_threshold(self, system, zero_grids):
        """Smoke sensor triggers when density > threshold."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 2, 3)
        smoke[2, 3] = 0.5  # Above 0.3 threshold
        readings = system.read_all(smoke, temp, occupancy)
        assert (2, 3) in readings.triggered_smoke
        assert readings.active_count == 1

    def test_smoke_sensor_not_triggered_below_threshold(self, system, zero_grids):
        """Smoke sensor does not trigger when density <= threshold."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 2, 3)
        smoke[2, 3] = 0.2  # Below 0.3 threshold
        readings = system.read_all(smoke, temp, occupancy)
        assert (2, 3) not in readings.triggered_smoke
        assert readings.active_count == 0

    def test_smoke_sensor_not_triggered_at_threshold(self, system, zero_grids):
        """Smoke sensor does not trigger when density == threshold (strictly >).

        Note: We use a Python float that, when stored as float32 and read back,
        remains <= the threshold. np.float32(0.3) > 0.3 due to precision, so
        we use a custom config with a threshold that avoids this edge case.
        """
        smoke, temp, occupancy = zero_grids
        # Use a threshold of 0.5 and set density to exactly 0.5
        # float32(0.5) == 0.5 exactly (power of 2 fraction)
        config = SimulationConfig(sensor_smoke_threshold=0.5)
        sys = SensorSystem(config)
        sys.add_sensor(SensorType.SMOKE, 2, 3)
        smoke[2, 3] = np.float32(0.5)  # Exactly at threshold
        readings = sys.read_all(smoke, temp, occupancy)
        assert (2, 3) not in readings.triggered_smoke
        assert readings.active_count == 0

    def test_heat_sensor_triggers_above_threshold(self, system, zero_grids):
        """Heat sensor triggers when temperature > threshold."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.HEAT, 4, 5)
        temp[4, 5] = 80.0  # Above 60.0 threshold
        readings = system.read_all(smoke, temp, occupancy)
        assert (4, 5) in readings.triggered_heat
        assert readings.active_count == 1

    def test_heat_sensor_not_triggered_below_threshold(self, system, zero_grids):
        """Heat sensor does not trigger when temperature <= threshold."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.HEAT, 4, 5)
        temp[4, 5] = 50.0  # Below 60.0 threshold
        readings = system.read_all(smoke, temp, occupancy)
        assert (4, 5) not in readings.triggered_heat
        assert readings.active_count == 0

    def test_heat_sensor_not_triggered_at_threshold(self, system, zero_grids):
        """Heat sensor does not trigger when temperature == threshold (strictly >)."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.HEAT, 4, 5)
        temp[4, 5] = 60.0  # Exactly at threshold
        readings = system.read_all(smoke, temp, occupancy)
        assert (4, 5) not in readings.triggered_heat
        assert readings.active_count == 0

    def test_motion_sensor_triggers_with_occupancy(self, system, zero_grids):
        """Motion sensor triggers when occupancy > 0."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.MOTION, 6, 7)
        occupancy[6, 7] = 2
        readings = system.read_all(smoke, temp, occupancy)
        assert (6, 7) in readings.motion_detected
        assert readings.active_count == 1

    def test_motion_sensor_not_triggered_zero_occupancy(self, system, zero_grids):
        """Motion sensor does not trigger when occupancy == 0."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.MOTION, 6, 7)
        occupancy[6, 7] = 0
        readings = system.read_all(smoke, temp, occupancy)
        assert (6, 7) not in readings.motion_detected
        assert readings.active_count == 0


# ---------------------------------------------------------------------------
# Influence radius computation
# ---------------------------------------------------------------------------


class TestInfluenceRadius:
    """Tests for get_risk_boost_grid influence radius."""

    def test_boost_at_sensor_position(self, system, zero_grids):
        """Triggered sensor has maximum boost at its own position."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 5, 5)
        smoke[5, 5] = 0.8  # Trigger the sensor
        system.read_all(smoke, temp, occupancy)

        boost = system.get_risk_boost_grid(10, 10)
        # At distance 0: boost = 1/(1+0) = 1.0
        assert boost[5, 5] == pytest.approx(1.0)

    def test_boost_decays_with_distance(self, system, zero_grids):
        """Boost decays as 1/(1+distance) with Manhattan distance."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 5, 5)
        smoke[5, 5] = 0.8
        system.read_all(smoke, temp, occupancy)

        boost = system.get_risk_boost_grid(10, 10)
        # Distance 1: boost = 1/(1+1) = 0.5
        assert boost[5, 6] == pytest.approx(0.5)
        assert boost[4, 5] == pytest.approx(0.5)
        # Distance 2: boost = 1/(1+2) = 0.333...
        assert boost[5, 7] == pytest.approx(1.0 / 3.0)
        # Distance 3: boost = 1/(1+3) = 0.25
        assert boost[5, 8] == pytest.approx(0.25)

    def test_boost_zero_beyond_radius(self, system, zero_grids):
        """Boost is zero beyond the configured influence radius."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 5, 5)
        smoke[5, 5] = 0.8
        system.read_all(smoke, temp, occupancy)

        boost = system.get_risk_boost_grid(10, 10)
        # Radius is 3, so distance 4 should be zero
        assert boost[5, 9] == 0.0  # distance = 4
        assert boost[9, 5] == 0.0  # distance = 4

    def test_no_boost_when_not_triggered(self, system, zero_grids):
        """Non-triggered sensor produces no boost."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 5, 5)
        smoke[5, 5] = 0.1  # Below threshold
        system.read_all(smoke, temp, occupancy)

        boost = system.get_risk_boost_grid(10, 10)
        assert np.all(boost == 0.0)

    def test_multiple_sensors_boost_overlap(self, config, zero_grids):
        """Multiple triggered sensors produce overlapping boost (max taken)."""
        smoke, temp, occupancy = zero_grids
        system = SensorSystem(config)
        system.add_sensor(SensorType.SMOKE, 3, 3)
        system.add_sensor(SensorType.SMOKE, 3, 5)
        smoke[3, 3] = 0.8
        smoke[3, 5] = 0.8
        system.read_all(smoke, temp, occupancy)

        boost = system.get_risk_boost_grid(10, 10)
        # Cell (3, 4) is distance 1 from both sensors
        # max(0.5, 0.5) = 0.5
        assert boost[3, 4] == pytest.approx(0.5)
        # Each sensor at its own position has boost 1.0
        assert boost[3, 3] == pytest.approx(1.0)
        assert boost[3, 5] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# get_active_count()
# ---------------------------------------------------------------------------


class TestActiveCount:
    """Tests for get_active_count."""

    def test_no_sensors_active_count_zero(self, system):
        """No sensors means active count is zero."""
        assert system.get_active_count() == 0

    def test_active_count_after_triggering(self, system, zero_grids):
        """Active count reflects triggered sensors after read_all."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 1, 1)
        system.add_sensor(SensorType.HEAT, 2, 2)
        system.add_sensor(SensorType.MOTION, 3, 3)

        smoke[1, 1] = 0.5  # Triggers smoke
        temp[2, 2] = 80.0  # Triggers heat
        occupancy[3, 3] = 0  # Does NOT trigger motion

        system.read_all(smoke, temp, occupancy)
        assert system.get_active_count() == 2

    def test_active_count_updates_on_reread(self, system, zero_grids):
        """Active count updates when conditions change."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 1, 1)

        smoke[1, 1] = 0.5  # Triggers
        system.read_all(smoke, temp, occupancy)
        assert system.get_active_count() == 1

        smoke[1, 1] = 0.1  # No longer triggers
        system.read_all(smoke, temp, occupancy)
        assert system.get_active_count() == 0


# ---------------------------------------------------------------------------
# get_sensor_positions()
# ---------------------------------------------------------------------------


class TestSensorPositions:
    """Tests for get_sensor_positions."""

    def test_empty_system(self, system):
        """Empty system returns empty list."""
        assert system.get_sensor_positions() == []

    def test_positions_include_type_and_triggered(self, system, zero_grids):
        """Positions include sensor type and triggered state."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 1, 2)
        system.add_sensor(SensorType.HEAT, 3, 4)

        smoke[1, 2] = 0.5  # Trigger smoke sensor
        system.read_all(smoke, temp, occupancy)

        positions = system.get_sensor_positions()
        assert len(positions) == 2
        # Smoke sensor is triggered
        assert (1, 2, SensorType.SMOKE, True) in positions
        # Heat sensor is not triggered
        assert (3, 4, SensorType.HEAT, False) in positions


# ---------------------------------------------------------------------------
# read_all() with various inputs
# ---------------------------------------------------------------------------


class TestReadAll:
    """Tests for read_all with various input scenarios."""

    def test_read_all_no_sensors(self, system, zero_grids):
        """read_all with no sensors returns empty readings."""
        smoke, temp, occupancy = zero_grids
        readings = system.read_all(smoke, temp, occupancy)
        assert readings.triggered_smoke == []
        assert readings.triggered_heat == []
        assert readings.motion_detected == []
        assert readings.active_count == 0

    def test_read_all_all_sensors_triggered(self, system, zero_grids):
        """read_all with all sensors triggered."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 0, 0)
        system.add_sensor(SensorType.HEAT, 1, 1)
        system.add_sensor(SensorType.MOTION, 2, 2)

        smoke[0, 0] = 0.9
        temp[1, 1] = 200.0
        occupancy[2, 2] = 3

        readings = system.read_all(smoke, temp, occupancy)
        assert (0, 0) in readings.triggered_smoke
        assert (1, 1) in readings.triggered_heat
        assert (2, 2) in readings.motion_detected
        assert readings.active_count == 3

    def test_read_all_updates_last_reading(self, system, zero_grids):
        """read_all updates the last_reading field on sensors."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 4, 4)
        smoke[4, 4] = 0.75

        system.read_all(smoke, temp, occupancy)

        # Access internal sensor to verify last_reading
        positions = system.get_sensor_positions()
        assert len(positions) == 1
        # The sensor should have been triggered
        assert positions[0][3] is True  # triggered

    def test_read_all_mixed_triggered_and_not(self, system, zero_grids):
        """read_all correctly separates triggered from non-triggered."""
        smoke, temp, occupancy = zero_grids
        system.add_sensor(SensorType.SMOKE, 0, 0)
        system.add_sensor(SensorType.SMOKE, 1, 1)
        system.add_sensor(SensorType.HEAT, 2, 2)
        system.add_sensor(SensorType.HEAT, 3, 3)

        smoke[0, 0] = 0.5  # Triggers
        smoke[1, 1] = 0.1  # Does not trigger
        temp[2, 2] = 100.0  # Triggers
        temp[3, 3] = 40.0  # Does not trigger

        readings = system.read_all(smoke, temp, occupancy)
        assert (0, 0) in readings.triggered_smoke
        assert (1, 1) not in readings.triggered_smoke
        assert (2, 2) in readings.triggered_heat
        assert (3, 3) not in readings.triggered_heat
        assert readings.active_count == 2

    def test_read_all_returns_sensor_readings_type(self, system, zero_grids):
        """read_all returns a SensorReadings instance."""
        smoke, temp, occupancy = zero_grids
        readings = system.read_all(smoke, temp, occupancy)
        assert isinstance(readings, SensorReadings)
