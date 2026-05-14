"""Property-based tests for SensorSystem (Properties 21–22).

Tests that sensors trigger exactly at their configured thresholds and that
the sensor influence radius is correctly bounded by Manhattan distance.

Testing framework: Hypothesis (as specified in design document).
"""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.sensors.sensor_system import SensorSystem, SensorType


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating sensor test inputs
# ---------------------------------------------------------------------------


@st.composite
def sensor_threshold_strategy(draw):
    """Generate random sensor placements and grid values for threshold testing.

    Returns (config, sensors_to_add, smoke_density, temperature, occupancy).
    """
    rows = draw(st.integers(min_value=5, max_value=15))
    cols = draw(st.integers(min_value=5, max_value=15))

    # Random thresholds within valid ranges
    smoke_threshold = draw(st.floats(min_value=0.01, max_value=0.99))
    heat_threshold = draw(st.floats(min_value=30.0, max_value=500.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        sensor_smoke_threshold=smoke_threshold,
        sensor_heat_threshold=heat_threshold,
    )

    # Generate a random number of sensors (1-10)
    num_sensors = draw(st.integers(min_value=1, max_value=10))
    sensors_to_add = []
    used_positions = set()

    for _ in range(num_sensors):
        r = draw(st.integers(min_value=0, max_value=rows - 1))
        c = draw(st.integers(min_value=0, max_value=cols - 1))
        if (r, c) in used_positions:
            continue
        used_positions.add((r, c))
        sensor_type = draw(st.sampled_from([SensorType.SMOKE, SensorType.HEAT, SensorType.MOTION]))
        sensors_to_add.append((sensor_type, r, c))

    # Generate grid values
    smoke_density = np.zeros((rows, cols), dtype=np.float32)
    temperature = np.full((rows, cols), 20.0, dtype=np.float32)
    occupancy = np.zeros((rows, cols), dtype=np.int32)

    # Fill random values at sensor positions and some other cells
    for sensor_type, r, c in sensors_to_add:
        if sensor_type == SensorType.SMOKE:
            # Generate values both above and below threshold
            smoke_density[r, c] = draw(st.floats(min_value=0.0, max_value=1.0))
        elif sensor_type == SensorType.HEAT:
            # Generate temperatures both above and below threshold
            temperature[r, c] = draw(st.floats(min_value=0.0, max_value=1000.0))
        elif sensor_type == SensorType.MOTION:
            # Generate occupancy 0 or positive
            occupancy[r, c] = draw(st.integers(min_value=0, max_value=5))

    return config, sensors_to_add, smoke_density, temperature, occupancy


@st.composite
def sensor_influence_strategy(draw):
    """Generate triggered sensors for influence radius testing.

    Returns (config, sensor_type, sensor_row, sensor_col, rows, cols).
    """
    rows = draw(st.integers(min_value=8, max_value=20))
    cols = draw(st.integers(min_value=8, max_value=20))
    radius = draw(st.integers(min_value=1, max_value=5))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        sensor_influence_radius=radius,
        sensor_smoke_threshold=0.1,
        sensor_heat_threshold=30.0,
    )

    # Place sensor at a random position
    sensor_row = draw(st.integers(min_value=0, max_value=rows - 1))
    sensor_col = draw(st.integers(min_value=0, max_value=cols - 1))
    sensor_type = draw(st.sampled_from([SensorType.SMOKE, SensorType.HEAT, SensorType.MOTION]))

    return config, sensor_type, sensor_row, sensor_col, rows, cols


# ---------------------------------------------------------------------------
# Property 21: Sensor triggers exactly at threshold
# ---------------------------------------------------------------------------


@given(data=sensor_threshold_strategy())
@settings(max_examples=100)
def test_sensor_triggers_exactly_at_threshold(data):
    """Property 21: For any smoke sensor with threshold T and smoke density d,
    the sensor is triggered if and only if d > T. For any heat sensor with
    threshold T and temperature t, the sensor is triggered if and only if t > T.
    For any motion sensor at cell (r, c), the sensor is triggered if and only
    if occupancy at (r, c) > 0.

    **Validates: Requirements 9.2, 9.3, 9.4**
    """
    config, sensors_to_add, smoke_density, temperature, occupancy = data

    system = SensorSystem(config)
    for sensor_type, r, c in sensors_to_add:
        system.add_sensor(sensor_type, r, c)

    readings = system.read_all(smoke_density, temperature, occupancy)

    # Verify each sensor's trigger state
    for sensor_type, r, c in sensors_to_add:
        if sensor_type == SensorType.SMOKE:
            density_val = float(smoke_density[r, c])
            expected_triggered = density_val > config.sensor_smoke_threshold
            actual_triggered = (r, c) in readings.triggered_smoke
            assert actual_triggered == expected_triggered, (
                f"Smoke sensor at ({r},{c}): density={density_val}, "
                f"threshold={config.sensor_smoke_threshold}, "
                f"expected_triggered={expected_triggered}, "
                f"actual_triggered={actual_triggered}"
            )
        elif sensor_type == SensorType.HEAT:
            temp_val = float(temperature[r, c])
            expected_triggered = temp_val > config.sensor_heat_threshold
            actual_triggered = (r, c) in readings.triggered_heat
            assert actual_triggered == expected_triggered, (
                f"Heat sensor at ({r},{c}): temperature={temp_val}, "
                f"threshold={config.sensor_heat_threshold}, "
                f"expected_triggered={expected_triggered}, "
                f"actual_triggered={actual_triggered}"
            )
        elif sensor_type == SensorType.MOTION:
            occ_val = int(occupancy[r, c])
            expected_triggered = occ_val > 0
            actual_triggered = (r, c) in readings.motion_detected
            assert actual_triggered == expected_triggered, (
                f"Motion sensor at ({r},{c}): occupancy={occ_val}, "
                f"expected_triggered={expected_triggered}, "
                f"actual_triggered={actual_triggered}"
            )


# ---------------------------------------------------------------------------
# Property 22: Sensor influence radius is correctly bounded
# ---------------------------------------------------------------------------


@given(data=sensor_influence_strategy())
@settings(max_examples=100)
def test_sensor_influence_radius_correctly_bounded(data):
    """Property 22: For any triggered sensor at position (r, c) with influence
    radius R, the risk boost grid has non-zero values only at cells within
    Manhattan distance R from (r, c), and zero values at all cells beyond
    distance R.

    **Validates: Requirements 9.5**
    """
    config, sensor_type, sensor_row, sensor_col, rows, cols = data
    radius = config.sensor_influence_radius

    system = SensorSystem(config)
    system.add_sensor(sensor_type, sensor_row, sensor_col)

    # Create grids that will trigger the sensor
    smoke_density = np.zeros((rows, cols), dtype=np.float32)
    temperature = np.full((rows, cols), 20.0, dtype=np.float32)
    occupancy = np.zeros((rows, cols), dtype=np.int32)

    if sensor_type == SensorType.SMOKE:
        smoke_density[sensor_row, sensor_col] = 1.0  # Well above any threshold
    elif sensor_type == SensorType.HEAT:
        temperature[sensor_row, sensor_col] = 1000.0  # Well above any threshold
    elif sensor_type == SensorType.MOTION:
        occupancy[sensor_row, sensor_col] = 5  # Well above 0

    # Trigger the sensor
    system.read_all(smoke_density, temperature, occupancy)

    # Get the risk boost grid
    boost_grid = system.get_risk_boost_grid(rows, cols)

    # Verify bounds for every cell
    for r in range(rows):
        for c in range(cols):
            manhattan_dist = abs(r - sensor_row) + abs(c - sensor_col)
            if manhattan_dist <= radius:
                # Cells within radius should have non-zero boost
                assert boost_grid[r, c] > 0.0, (
                    f"Cell ({r},{c}) is within radius {radius} "
                    f"(distance={manhattan_dist}) from sensor at "
                    f"({sensor_row},{sensor_col}) but has zero boost"
                )
            else:
                # Cells beyond radius should have zero boost
                assert boost_grid[r, c] == 0.0, (
                    f"Cell ({r},{c}) is beyond radius {radius} "
                    f"(distance={manhattan_dist}) from sensor at "
                    f"({sensor_row},{sensor_col}) but has non-zero "
                    f"boost={boost_grid[r, c]}"
                )
