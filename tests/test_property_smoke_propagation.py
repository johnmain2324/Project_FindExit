"""Property-based tests for SmokePropagationModule (Properties 5–7).

Tests smoke coverage vs fire coverage, danger score formula correctness,
and smoke density decay with distance using Hypothesis strategies to
generate random grid configurations.

Testing framework: Hypothesis (as specified in design document).
"""

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.simulation.fire_propagation import FirePropagationModule
from smart_evacuation.simulation.smoke_propagation import SmokePropagationModule


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating grid configurations
# ---------------------------------------------------------------------------


@st.composite
def fire_smoke_grid_strategy(draw):
    """Generate a random grid configuration with fires and obstacles.

    Returns (rows, cols, fire_positions, obstacle_positions, config).
    Fire and obstacle positions do not overlap.
    """
    rows = draw(st.integers(min_value=5, max_value=15))
    cols = draw(st.integers(min_value=5, max_value=15))

    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    fire_positions = draw(
        st.lists(
            st.sampled_from(all_positions),
            min_size=1,
            max_size=min(8, len(all_positions) // 3),
            unique=True,
        )
    )

    non_fire_positions = [p for p in all_positions if p not in fire_positions]
    obstacle_positions = draw(
        st.lists(
            st.sampled_from(non_fire_positions) if non_fire_positions else st.nothing(),
            min_size=0,
            max_size=min(10, len(non_fire_positions) // 3) if non_fire_positions else 0,
            unique=True,
        )
    )

    # Config with valid ranges
    spread_speed = draw(st.integers(min_value=1, max_value=4))
    burn_probability = draw(st.floats(min_value=0.3, max_value=1.0))
    max_heat = draw(st.floats(min_value=0.5, max_value=2.0))
    heat_increment = draw(st.floats(min_value=0.05, max_value=0.5))
    smoke_multiplier = draw(st.floats(min_value=1.0, max_value=5.0))
    density_decay = draw(st.floats(min_value=0.05, max_value=0.3))

    config = SimulationConfig(
        fire_spread_speed=spread_speed,
        fire_burn_probability=burn_probability,
        fire_max_heat=max_heat,
        fire_heat_increment=heat_increment,
        smoke_spread_rate_multiplier=smoke_multiplier,
        smoke_density_decay=density_decay,
    )

    return rows, cols, fire_positions, obstacle_positions, config


@st.composite
def single_fire_open_grid_strategy(draw):
    """Generate a grid with a single fire source and no obstacles.

    Used for testing density decay with distance (Property 7).
    Returns (rows, cols, fire_row, fire_col, config).
    """
    rows = draw(st.integers(min_value=7, max_value=15))
    cols = draw(st.integers(min_value=7, max_value=15))

    # Place fire away from edges so we can measure decay in all directions
    fire_row = draw(st.integers(min_value=2, max_value=rows - 3))
    fire_col = draw(st.integers(min_value=2, max_value=cols - 3))

    density_decay = draw(st.floats(min_value=0.05, max_value=0.3))

    config = SimulationConfig(
        fire_spread_speed=1,
        fire_burn_probability=1.0,
        fire_max_heat=1.0,
        fire_heat_increment=0.5,
        smoke_spread_rate_multiplier=2.0,
        smoke_density_decay=density_decay,
    )

    return rows, cols, fire_row, fire_col, config


# ---------------------------------------------------------------------------
# Property 5: Smoke coverage grows at least as fast as fire coverage
# ---------------------------------------------------------------------------


@given(data=fire_smoke_grid_strategy())
@settings(max_examples=100)
def test_smoke_coverage_grows_at_least_as_fast_as_fire(data):
    """Property 5: For any initial fire configuration, after the same number
    of simulation time steps, the count of smoke-affected cells (density > 0)
    is >= the count of fire cells.

    **Validates: Requirements 2.1**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Force fire to spread with p=1.0 so fire actually grows
    config.fire_burn_probability = 1.0
    config.fire_spread_speed = 1

    # Ensure smoke evaluates at least as often as fire
    # effective_interval = max(1, fire_spread_speed // smoke_spread_rate_multiplier)
    # With fire_spread_speed=1, effective_interval=1, so smoke evaluates every step
    config.smoke_spread_rate_multiplier = 2.0

    fire_module = FirePropagationModule(config)
    fire_module.initialize(rows, cols, fire_positions)

    smoke_module = SmokePropagationModule(config)
    smoke_module.initialize(rows, cols)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    # Run simulation for several steps
    num_steps = 5
    for _ in range(num_steps):
        fire_module.step(obstacle_mask)
        fire_mask = fire_module.get_fire_mask()
        heat_grid = fire_module.get_heat_grid()
        smoke_module.step(fire_mask, heat_grid, obstacle_mask)

        # Count fire cells and smoke-affected cells
        fire_count = int(fire_mask.sum())
        density_grid = smoke_module.get_density_grid()
        smoke_count = int((density_grid > 0).sum())

        assert smoke_count >= fire_count, (
            f"Smoke coverage ({smoke_count}) < fire coverage ({fire_count})"
        )


# ---------------------------------------------------------------------------
# Property 6: Smoke danger score equals weighted combination
# ---------------------------------------------------------------------------


@given(data=fire_smoke_grid_strategy())
@settings(max_examples=100)
def test_smoke_danger_score_equals_weighted_combination(data):
    """Property 6: For any cell with smoke density d in [0, 1] and
    temperature t >= 0, the computed danger score equals
    0.6 * d + 0.4 * (t / 1000.0), clamped to [0, 1].

    After running smoke propagation, verify the danger grid matches the
    formula for all cells.

    **Validates: Requirements 2.2, 2.3**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Force smoke to propagate on first step
    config.fire_spread_speed = 1
    config.smoke_spread_rate_multiplier = 2.0

    smoke_module = SmokePropagationModule(config)
    smoke_module.initialize(rows, cols)

    # Create fire and heat grids
    fire_mask = np.zeros((rows, cols), dtype=bool)
    heat_grid = np.zeros((rows, cols), dtype=np.float32)
    for r, c in fire_positions:
        fire_mask[r, c] = True
        heat_grid[r, c] = config.fire_max_heat

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    # Run smoke propagation
    smoke_module.step(fire_mask, heat_grid, obstacle_mask)

    # Get resulting grids
    density = smoke_module.get_density_grid()
    temperature = smoke_module.get_temperature_grid()
    danger = smoke_module.get_danger_grid()

    # Verify danger formula for all cells
    normalized_temp = np.clip(temperature / 1000.0, 0.0, 1.0)
    expected_danger = np.clip(
        0.6 * density + 0.4 * normalized_temp, 0.0, 1.0
    )

    # Use tolerance for floating point comparison
    assert np.allclose(danger, expected_danger, atol=1e-5), (
        f"Danger grid does not match formula. "
        f"Max difference: {np.max(np.abs(danger - expected_danger))}"
    )

    # Also verify all danger values are in [0, 1]
    assert np.all(danger >= 0.0), "Danger values below 0"
    assert np.all(danger <= 1.0), "Danger values above 1"


# ---------------------------------------------------------------------------
# Property 7: Smoke density decays with distance from fire source
# ---------------------------------------------------------------------------


@given(data=single_fire_open_grid_strategy())
@settings(max_examples=100)
def test_smoke_density_decays_with_distance(data):
    """Property 7: For any grid with a single fire source, after smoke
    propagation, smoke density at distance D from the source is <= smoke
    density at distance D-1 (monotonically non-increasing with Manhattan
    distance).

    **Validates: Requirements 2.5**
    """
    rows, cols, fire_row, fire_col, config = data

    smoke_module = SmokePropagationModule(config)
    smoke_module.initialize(rows, cols)

    # Single fire source
    fire_mask = np.zeros((rows, cols), dtype=bool)
    fire_mask[fire_row, fire_col] = True
    heat_grid = np.zeros((rows, cols), dtype=np.float32)
    heat_grid[fire_row, fire_col] = config.fire_max_heat
    obstacle_mask = np.zeros((rows, cols), dtype=bool)

    # Run smoke propagation (effective_interval=1 with these settings)
    smoke_module.step(fire_mask, heat_grid, obstacle_mask)

    density = smoke_module.get_density_grid()

    # Group cells by Manhattan distance from fire source
    max_distance = rows + cols - 2
    for d in range(1, max_distance + 1):
        # Get max density at distance d and d-1
        density_at_d_minus_1 = []
        density_at_d = []

        for r in range(rows):
            for c in range(cols):
                manhattan = abs(r - fire_row) + abs(c - fire_col)
                if manhattan == d - 1:
                    density_at_d_minus_1.append(float(density[r, c]))
                elif manhattan == d:
                    density_at_d.append(float(density[r, c]))

        if not density_at_d_minus_1 or not density_at_d:
            continue

        # The maximum density at distance d should be <= maximum density at d-1
        # (In an open grid with no obstacles, all cells at the same distance
        # have the same density, so max is representative)
        max_density_d_minus_1 = max(density_at_d_minus_1)
        max_density_d = max(density_at_d)

        assert max_density_d <= max_density_d_minus_1 + 1e-6, (
            f"Density at distance {d} ({max_density_d:.4f}) > "
            f"density at distance {d-1} ({max_density_d_minus_1:.4f})"
        )
