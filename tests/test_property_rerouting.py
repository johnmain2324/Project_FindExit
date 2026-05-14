"""Property-based tests for dynamic rerouting and path cache consistency (Property 12).

Tests that the path cache is consistent with the risk state:
- If the risk grid has not changed along the cached path, the cache returns the same path.
- If any cell on the cached path has its risk score change (exceeding threshold),
  the cache is invalidated and check_reroute returns True.

Testing framework: Hypothesis (as specified in design document).

**Validates: Requirements 5.1, 5.5**
"""

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager
from smart_evacuation.pathfinding.pathfinder import Pathfinder


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------


@st.composite
def cache_consistency_strategy(draw):
    """Generate a grid with a valid path, then optionally mutate risk along the path.

    Returns (config, graph_manager, risk_grid, start, end, mutate_on_path, new_risk_value).
    - mutate_on_path: bool — whether to change risk on a cell along the cached path
    - new_risk_value: float — the new risk value to set on the mutated cell
    """
    rows = draw(st.integers(min_value=5, max_value=12))
    cols = draw(st.integers(min_value=5, max_value=12))

    threshold = draw(st.floats(min_value=0.3, max_value=0.9))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        path_distance_weight=1.0,
        path_risk_weight=5.0,
        path_smoke_weight=3.0,
        path_danger_threshold=threshold,
        path_cache_enabled=True,
    )

    gm = GraphManager(rows, cols)

    # Generate a risk grid with values below the threshold (safe)
    risk_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=threshold - 0.01),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    # Pick start and end positions
    start = (0, 0)
    end = (rows - 1, cols - 1)

    # Whether to mutate risk on the path
    mutate_on_path = draw(st.booleans())

    # New risk value: either below threshold (no reroute) or above (triggers reroute)
    if mutate_on_path:
        new_risk_value = draw(
            st.floats(min_value=threshold + 0.01, max_value=1.0)
        )
    else:
        new_risk_value = draw(
            st.floats(min_value=0.0, max_value=threshold - 0.01)
        )

    return config, gm, risk_grid, start, end, mutate_on_path, new_risk_value


# ---------------------------------------------------------------------------
# Property 12: Path cache is consistent with risk state
# ---------------------------------------------------------------------------


@given(data=cache_consistency_strategy())
@settings(max_examples=100)
def test_cache_returns_same_path_when_risk_unchanged(data):
    """Property 12 (part 1): For any start/end pair, if the risk grid has not
    changed along the cached path since the last computation, the cache returns
    the same path.

    **Validates: Requirements 5.1, 5.5**
    """
    config, gm, risk_grid, start, end, _, _ = data

    pathfinder = Pathfinder(gm, config)

    # Compute initial path
    result1 = pathfinder.find_path(start, end, risk_grid)
    assume(len(result1.path) > 0)

    # Call again with the same risk grid — should return cached path
    result2 = pathfinder.find_path(start, end, risk_grid)

    assert result1.path == result2.path, (
        f"Cache should return same path when risk unchanged. "
        f"First: {result1.path}, Second: {result2.path}"
    )


@given(data=cache_consistency_strategy())
@settings(max_examples=100)
def test_cache_invalidated_when_risk_exceeds_threshold(data):
    """Property 12 (part 2): If any cell on the cached path has its risk score
    change to exceed the danger threshold, the cache is invalidated and
    check_reroute returns True.

    **Validates: Requirements 5.1, 5.5**
    """
    config, gm, risk_grid, start, end, mutate_on_path, new_risk_value = data

    # Only test the mutation case
    assume(mutate_on_path is True)

    pathfinder = Pathfinder(gm, config)

    # Compute initial path (all cells below threshold)
    result1 = pathfinder.find_path(start, end, risk_grid)
    assume(len(result1.path) > 1)  # Need at least 2 cells to mutate an intermediate

    # Pick a cell on the path to mutate (not start or end for clarity)
    path = result1.path
    # Choose a cell in the middle of the path
    mid_idx = len(path) // 2
    mutate_cell = path[mid_idx]

    # Mutate the risk grid at that cell to exceed threshold
    modified_risk = risk_grid.copy()
    modified_risk[mutate_cell[0], mutate_cell[1]] = new_risk_value

    # check_reroute should return True since a cell on the path exceeds threshold
    assert pathfinder.check_reroute(path, modified_risk) is True, (
        f"check_reroute should return True when cell {mutate_cell} "
        f"has risk {new_risk_value} > threshold {config.path_danger_threshold}"
    )

    # Finding path again with modified risk should NOT use the old cached path
    # (because the cached path now has a cell exceeding threshold)
    result2 = pathfinder.find_path(start, end, modified_risk)

    # The new result should either:
    # 1. Find a different path avoiding the high-risk cell, OR
    # 2. Return the same path but flagged as high-risk
    if result2.path == path:
        # If same path is returned, it must be flagged as high-risk
        assert result2.is_high_risk is True, (
            f"If the same path is returned after risk increase, it must be flagged high-risk"
        )
    # Otherwise a different (safer) path was found — that's also valid


@given(data=cache_consistency_strategy())
@settings(max_examples=100)
def test_check_reroute_false_when_risk_below_threshold(data):
    """Property 12 (part 3): If no cell on the cached path exceeds the danger
    threshold, check_reroute returns False and the cache remains valid.

    **Validates: Requirements 5.1, 5.5**
    """
    config, gm, risk_grid, start, end, mutate_on_path, new_risk_value = data

    # Only test the non-mutation case (risk stays below threshold)
    assume(mutate_on_path is False)

    pathfinder = Pathfinder(gm, config)

    # Compute initial path
    result1 = pathfinder.find_path(start, end, risk_grid)
    assume(len(result1.path) > 0)

    path = result1.path

    # Modify a cell on the path but keep it below threshold
    modified_risk = risk_grid.copy()
    mid_idx = len(path) // 2
    mutate_cell = path[mid_idx]
    modified_risk[mutate_cell[0], mutate_cell[1]] = new_risk_value

    # check_reroute should return False since all cells are below threshold
    assert pathfinder.check_reroute(path, modified_risk) is False, (
        f"check_reroute should return False when all cells below threshold. "
        f"Cell {mutate_cell} has risk {new_risk_value}, threshold={config.path_danger_threshold}"
    )
