"""Property-based tests for RiskMapSystem (Properties 8–9).

Tests that risk scores equal the weighted sum formula and that all risk
scores are normalized to [0.0, 1.0] under any input combination.

Testing framework: Hypothesis (as specified in design document).
"""

from collections import deque

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.risk.risk_map import RiskMapSystem


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating risk map inputs
# ---------------------------------------------------------------------------


@st.composite
def risk_map_inputs_strategy(draw):
    """Generate random fire masks, smoke density, temperature, and sensor boost grids.

    Returns (config, fire_mask, smoke_density, temperature_grid, sensor_boost_or_none).
    """
    rows = draw(st.integers(min_value=3, max_value=12))
    cols = draw(st.integers(min_value=3, max_value=12))

    # Config with random weights in valid range [0.0, 1.0]
    w_fire = draw(st.floats(min_value=0.0, max_value=1.0))
    w_smoke = draw(st.floats(min_value=0.0, max_value=1.0))
    w_temp = draw(st.floats(min_value=0.0, max_value=1.0))
    w_movement = draw(st.floats(min_value=0.0, max_value=1.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        risk_fire_weight=w_fire,
        risk_smoke_weight=w_smoke,
        risk_temperature_weight=w_temp,
        risk_movement_weight=w_movement,
    )

    # Generate fire mask (boolean)
    fire_mask = draw(
        st.lists(
            st.lists(st.booleans(), min_size=cols, max_size=cols),
            min_size=rows,
            max_size=rows,
        )
    )
    fire_mask = np.array(fire_mask, dtype=bool)

    # Generate smoke density in [0.0, 1.0]
    smoke_density = draw(
        st.lists(
            st.lists(
                st.floats(min_value=0.0, max_value=1.0),
                min_size=cols,
                max_size=cols,
            ),
            min_size=rows,
            max_size=rows,
        )
    )
    smoke_density = np.array(smoke_density, dtype=np.float32)

    # Generate temperature in [0.0, 1200.0] (can exceed max for testing clamp)
    temperature_grid = draw(
        st.lists(
            st.lists(
                st.floats(min_value=0.0, max_value=1200.0),
                min_size=cols,
                max_size=cols,
            ),
            min_size=rows,
            max_size=rows,
        )
    )
    temperature_grid = np.array(temperature_grid, dtype=np.float32)

    # Optionally generate sensor boost
    use_sensor_boost = draw(st.booleans())
    if use_sensor_boost:
        sensor_boost = draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=2.0),
                    min_size=cols,
                    max_size=cols,
                ),
                min_size=rows,
                max_size=rows,
            )
        )
        sensor_boost = np.array(sensor_boost, dtype=np.float32)
    else:
        sensor_boost = None

    return config, fire_mask, smoke_density, temperature_grid, sensor_boost


@st.composite
def extreme_inputs_strategy(draw):
    """Generate extreme input values to stress-test normalization bounds.

    Returns (config, fire_mask, smoke_density, temperature_grid, sensor_boost).
    """
    rows = draw(st.integers(min_value=3, max_value=10))
    cols = draw(st.integers(min_value=3, max_value=10))

    # Use maximum weights
    w_fire = draw(st.floats(min_value=0.5, max_value=1.0))
    w_smoke = draw(st.floats(min_value=0.5, max_value=1.0))
    w_temp = draw(st.floats(min_value=0.5, max_value=1.0))
    w_movement = draw(st.floats(min_value=0.5, max_value=1.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        risk_fire_weight=w_fire,
        risk_smoke_weight=w_smoke,
        risk_temperature_weight=w_temp,
        risk_movement_weight=w_movement,
    )

    # Extreme fire: all cells on fire or no cells on fire
    all_fire = draw(st.booleans())
    fire_mask = np.full((rows, cols), all_fire, dtype=bool)

    # Extreme smoke: all 1.0 or all 0.0
    smoke_val = draw(st.sampled_from([0.0, 1.0]))
    smoke_density = np.full((rows, cols), smoke_val, dtype=np.float32)

    # Extreme temperature: ambient (20) or very high (2000)
    temp_val = draw(st.sampled_from([0.0, 20.0, 1000.0, 2000.0]))
    temperature_grid = np.full((rows, cols), temp_val, dtype=np.float32)

    # Large sensor boost
    boost_val = draw(st.floats(min_value=0.0, max_value=5.0))
    sensor_boost = np.full((rows, cols), boost_val, dtype=np.float32)

    return config, fire_mask, smoke_density, temperature_grid, sensor_boost


# ---------------------------------------------------------------------------
# Helper: replicate fire proximity BFS computation
# ---------------------------------------------------------------------------


def compute_fire_proximity(fire_mask: np.ndarray) -> np.ndarray:
    """Replicate the BFS-based fire proximity computation from RiskMapSystem.

    Cells on fire have risk 1.0. Other cells decay as 1/(1+distance)
    where distance is the Manhattan distance to the nearest fire cell.
    """
    rows, cols = fire_mask.shape
    proximity = np.zeros((rows, cols), dtype=np.float32)

    if not np.any(fire_mask):
        return proximity

    distance = np.full((rows, cols), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()

    fire_positions = np.argwhere(fire_mask)
    for pos in fire_positions:
        r, c = int(pos[0]), int(pos[1])
        distance[r, c] = 0
        queue.append((r, c))

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while queue:
        r, c = queue.popleft()
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and distance[nr, nc] == -1:
                distance[nr, nc] = distance[r, c] + 1
                queue.append((nr, nc))

    reachable = distance >= 0
    proximity[reachable] = 1.0 / (1.0 + distance[reachable].astype(np.float32))

    return proximity


# ---------------------------------------------------------------------------
# Property 8: Risk score equals weighted sum of components
# ---------------------------------------------------------------------------


@given(data=risk_map_inputs_strategy())
@settings(max_examples=100)
def test_risk_score_equals_weighted_sum(data):
    """Property 8: For any cell with fire proximity risk f, smoke density s,
    normalized temperature t, and movement cost m, the computed risk score
    equals clamp(0, 1, w_f*f + w_s*s + w_t*t + w_m*m + sensor_boost)
    using the configured weights.

    **Validates: Requirements 3.1**
    """
    config, fire_mask, smoke_density, temperature_grid, sensor_boost = data

    risk_system = RiskMapSystem(config)
    heat_grid = np.zeros_like(fire_mask, dtype=np.float32)

    risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost)
    actual_risk = risk_system.get_risk_grid()

    # Replicate the computation
    fire_proximity = compute_fire_proximity(fire_mask)
    smoke_component = np.clip(smoke_density.astype(np.float32), 0.0, 1.0)

    max_temp = 1000.0
    ambient_temp = 20.0
    temp_range = max_temp - ambient_temp
    normalized_temp = np.clip(
        (temperature_grid.astype(np.float32) - ambient_temp) / temp_range,
        0.0,
        1.0,
    )

    # Movement cost is zeros (placeholder)
    rows, cols = fire_mask.shape
    movement_cost = np.zeros((rows, cols), dtype=np.float32)

    # Sensor boost
    if sensor_boost is not None:
        boost = np.clip(sensor_boost.astype(np.float32), 0.0, 1.0)
    else:
        boost = np.zeros((rows, cols), dtype=np.float32)

    expected_risk = np.clip(
        config.risk_fire_weight * fire_proximity
        + config.risk_smoke_weight * smoke_component
        + config.risk_temperature_weight * normalized_temp
        + config.risk_movement_weight * movement_cost
        + boost,
        0.0,
        1.0,
    )

    assert np.allclose(actual_risk, expected_risk, atol=1e-5), (
        f"Risk grid does not match weighted sum formula. "
        f"Max difference: {np.max(np.abs(actual_risk - expected_risk))}"
    )


# ---------------------------------------------------------------------------
# Property 9: Risk scores are normalized to [0.0, 1.0]
# ---------------------------------------------------------------------------


@given(data=extreme_inputs_strategy())
@settings(max_examples=100)
def test_risk_scores_normalized_to_0_1(data):
    """Property 9: For any combination of fire, smoke, temperature, and
    movement cost inputs (including extreme values), all computed risk
    scores are in the range [0.0, 1.0].

    **Validates: Requirements 3.3**
    """
    config, fire_mask, smoke_density, temperature_grid, sensor_boost = data

    risk_system = RiskMapSystem(config)
    heat_grid = np.zeros_like(fire_mask, dtype=np.float32)

    risk_system.update(fire_mask, heat_grid, smoke_density, temperature_grid, sensor_boost)
    risk_grid = risk_system.get_risk_grid()

    # All values must be in [0.0, 1.0]
    assert np.all(risk_grid >= 0.0), (
        f"Risk values below 0.0 found. Min: {np.min(risk_grid)}"
    )
    assert np.all(risk_grid <= 1.0), (
        f"Risk values above 1.0 found. Max: {np.max(risk_grid)}"
    )
