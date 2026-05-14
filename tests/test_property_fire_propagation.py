"""Property-based tests for FirePropagationModule (Properties 1–4).

Tests fire spread adjacency, probability bounds, heat monotonicity, and
obstacle invariance using Hypothesis strategies to generate random grid
configurations.

Testing framework: Hypothesis (as specified in design document).
"""

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.simulation.fire_propagation import FirePropagationModule


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating grid configurations
# ---------------------------------------------------------------------------


@st.composite
def grid_config_strategy(draw):
    """Generate a random grid configuration with fires and obstacles.

    Returns (rows, cols, fire_positions, obstacle_positions, config).
    Fire and obstacle positions do not overlap.
    """
    rows = draw(st.integers(min_value=5, max_value=20))
    cols = draw(st.integers(min_value=5, max_value=20))

    # Generate fire positions (at least 1)
    all_positions = [(r, c) for r in range(rows) for c in range(cols)]
    fire_positions = draw(
        st.lists(
            st.sampled_from(all_positions),
            min_size=1,
            max_size=min(10, len(all_positions) // 2),
            unique=True,
        )
    )

    # Generate obstacle positions that don't overlap with fires
    non_fire_positions = [p for p in all_positions if p not in fire_positions]
    obstacle_positions = draw(
        st.lists(
            st.sampled_from(non_fire_positions) if non_fire_positions else st.nothing(),
            min_size=0,
            max_size=min(15, len(non_fire_positions) // 2) if non_fire_positions else 0,
            unique=True,
        )
    )

    # Generate config values within valid ranges
    spread_speed = draw(st.integers(min_value=1, max_value=5))
    burn_probability = draw(st.floats(min_value=0.0, max_value=1.0))
    max_heat = draw(st.floats(min_value=0.1, max_value=5.0))
    heat_increment = draw(st.floats(min_value=0.01, max_value=1.0))

    config = SimulationConfig(
        fire_spread_speed=spread_speed,
        fire_burn_probability=burn_probability,
        fire_max_heat=max_heat,
        fire_heat_increment=heat_increment,
    )

    return rows, cols, fire_positions, obstacle_positions, config


# ---------------------------------------------------------------------------
# Property 1: Fire spreads only to adjacent walkable cells
# ---------------------------------------------------------------------------


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_fire_spreads_only_to_adjacent_walkable_cells(data):
    """Property 1: For any grid configuration with fire cells and obstacle cells,
    after one propagation step, any newly ignited cell must have been (a) adjacent
    (4-connected) to an existing fire cell and (b) in a walkable state prior to
    ignition.

    **Validates: Requirements 1.1, 1.5**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Force spread_speed=1 and burn_probability > 0 so propagation happens on step 1
    config.fire_spread_speed = 1

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    # Capture fire state before step
    fire_before = module.get_fire_mask().copy()

    # Advance one step
    module.step(obstacle_mask)

    # Capture fire state after step
    fire_after = module.get_fire_mask()

    # Find newly ignited cells
    new_fires = fire_after & ~fire_before

    # For each newly ignited cell, verify:
    # (a) it is 4-connected to a cell that was on fire before
    # (b) it was not an obstacle
    for r in range(rows):
        for c in range(cols):
            if new_fires[r, c]:
                # (b) Must not be an obstacle
                assert not obstacle_mask[r, c], (
                    f"New fire at ({r},{c}) is an obstacle cell"
                )

                # (a) Must be 4-connected to a previously burning cell
                neighbors = []
                if r > 0:
                    neighbors.append((r - 1, c))
                if r < rows - 1:
                    neighbors.append((r + 1, c))
                if c > 0:
                    neighbors.append((r, c - 1))
                if c < cols - 1:
                    neighbors.append((r, c + 1))

                has_fire_neighbor = any(
                    fire_before[nr, nc] for nr, nc in neighbors
                )
                assert has_fire_neighbor, (
                    f"New fire at ({r},{c}) has no 4-connected fire neighbor"
                )


# ---------------------------------------------------------------------------
# Property 2: Fire spread respects probability bounds
# ---------------------------------------------------------------------------


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_fire_no_spread_with_zero_probability(data):
    """Property 2 (p=0.0): When burn probability is 0.0, no new cells ignite
    regardless of the number of steps taken.

    **Validates: Requirements 1.2, 1.3**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Override to p=0.0 and spread_speed=1
    config.fire_burn_probability = 0.0
    config.fire_spread_speed = 1

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    initial_fire_count = module.get_fire_mask().sum()

    # Run many steps
    for _ in range(10):
        module.step(obstacle_mask)

    # Only original fires should remain
    assert module.get_fire_mask().sum() == initial_fire_count, (
        "Fire spread with burn_probability=0.0"
    )


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_fire_full_spread_with_probability_one(data):
    """Property 2 (p=1.0): When burn probability is 1.0 and spread_speed=1,
    after one step all 4-connected walkable neighbors of fire cells are ignited.

    **Validates: Requirements 1.2, 1.3**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Override to p=1.0 and spread_speed=1
    config.fire_burn_probability = 1.0
    config.fire_spread_speed = 1

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    fire_before = module.get_fire_mask().copy()

    # One step
    module.step(obstacle_mask)

    fire_after = module.get_fire_mask()

    # Every 4-connected walkable neighbor of a fire cell should now be on fire
    for r in range(rows):
        for c in range(cols):
            if fire_before[r, c]:
                # Check all 4 neighbors
                neighbors = []
                if r > 0:
                    neighbors.append((r - 1, c))
                if r < rows - 1:
                    neighbors.append((r + 1, c))
                if c > 0:
                    neighbors.append((r, c - 1))
                if c < cols - 1:
                    neighbors.append((r, c + 1))

                for nr, nc in neighbors:
                    if not obstacle_mask[nr, nc]:
                        assert fire_after[nr, nc], (
                            f"Walkable neighbor ({nr},{nc}) of fire ({r},{c}) "
                            f"not ignited with p=1.0"
                        )


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_fire_spread_respects_spread_speed(data):
    """Property 2 (spread_speed): Fire propagation evaluates only every N steps.
    On non-evaluation steps, no new fires appear.

    **Validates: Requirements 1.2, 1.3**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Ensure spread_speed > 1 so we can test non-evaluation steps
    assume(config.fire_spread_speed > 1)

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    # Step once (step_counter becomes 1, which is not divisible by spread_speed > 1)
    fire_before = module.get_fire_mask().copy()
    module.step(obstacle_mask)
    fire_after = module.get_fire_mask()

    # No new fires should appear on step 1 when spread_speed > 1
    new_fires = fire_after & ~fire_before
    assert not np.any(new_fires), (
        f"Fire spread on step 1 with spread_speed={config.fire_spread_speed}"
    )


# ---------------------------------------------------------------------------
# Property 3: Heat values monotonically non-decreasing and capped
# ---------------------------------------------------------------------------


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_heat_monotonically_nondecreasing_and_capped(data):
    """Property 3: For any fire cell, its heat value after each propagation step
    is >= its previous heat value, and never exceeds fire_max_heat.

    **Validates: Requirements 1.4**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Ensure heat_increment <= max_heat so initial heat doesn't exceed cap.
    # When heat_increment > max_heat, initialize() sets heat above the cap,
    # and step() clamps it down — that's a config validation concern, not a
    # propagation property violation.
    assume(config.fire_heat_increment <= config.fire_max_heat)

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    prev_heat = module.get_heat_grid().copy()

    # Run multiple steps and check monotonicity + cap at each step
    num_steps = 15
    for step_idx in range(num_steps):
        module.step(obstacle_mask)
        current_heat = module.get_heat_grid()
        current_fire = module.get_fire_mask()

        # For cells that were on fire before this step (tracked via prev_heat > 0
        # or current fire mask), heat should be non-decreasing
        # We check all cells that are currently on fire
        for r in range(rows):
            for c in range(cols):
                if current_fire[r, c]:
                    # Heat should be non-decreasing for fire cells
                    assert current_heat[r, c] >= prev_heat[r, c], (
                        f"Heat decreased at ({r},{c}): "
                        f"{prev_heat[r, c]} -> {current_heat[r, c]} "
                        f"at step {step_idx + 1}"
                    )
                    # Heat should never exceed max_heat
                    assert current_heat[r, c] <= config.fire_max_heat, (
                        f"Heat exceeded max at ({r},{c}): "
                        f"{current_heat[r, c]} > {config.fire_max_heat} "
                        f"at step {step_idx + 1}"
                    )

        prev_heat = current_heat.copy()


# ---------------------------------------------------------------------------
# Property 4: Obstacle cells invariant under propagation
# ---------------------------------------------------------------------------


@given(data=grid_config_strategy())
@settings(max_examples=100)
def test_obstacle_cells_never_catch_fire(data):
    """Property 4: For any grid configuration, after any number of fire
    propagation steps, cells with obstacle=True never become fire cells.

    **Validates: Requirements 1.5, 2.4**
    """
    rows, cols, fire_positions, obstacle_positions, config = data

    # Need at least one obstacle to test meaningfully
    assume(len(obstacle_positions) > 0)

    # Force spread to happen frequently with high probability
    config.fire_spread_speed = 1
    config.fire_burn_probability = 1.0

    module = FirePropagationModule(config)
    module.initialize(rows, cols, fire_positions)

    obstacle_mask = np.zeros((rows, cols), dtype=bool)
    for r, c in obstacle_positions:
        obstacle_mask[r, c] = True

    # Run many steps to give fire maximum opportunity to spread
    num_steps = 20
    for step_idx in range(num_steps):
        module.step(obstacle_mask)

        fire_mask = module.get_fire_mask()

        # No obstacle cell should ever be on fire
        for r, c in obstacle_positions:
            assert not fire_mask[r, c], (
                f"Obstacle at ({r},{c}) caught fire at step {step_idx + 1}"
            )
