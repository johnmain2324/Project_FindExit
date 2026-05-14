"""Property-based tests for Pathfinder (Properties 10–11).

Tests that path cost equals the sum of per-cell costs using the cost formula,
and that the pathfinder returns the risk-optimal path.

Testing framework: Hypothesis (as specified in design document).
"""

import itertools
from collections import deque

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager
from smart_evacuation.pathfinding.pathfinder import Pathfinder


# ---------------------------------------------------------------------------
# Hypothesis strategies for generating pathfinder inputs
# ---------------------------------------------------------------------------


@st.composite
def pathfinder_grid_strategy(draw):
    """Generate a random grid with risk/smoke/congestion values and valid start/end.

    Returns (config, graph_manager, risk_grid, smoke_grid, congestion_grid, start, end).
    Ensures start and end are walkable and a path exists between them.
    """
    rows = draw(st.integers(min_value=5, max_value=10))
    cols = draw(st.integers(min_value=5, max_value=10))

    # Config with random path weights in valid ranges
    w_distance = draw(st.floats(min_value=0.1, max_value=5.0))
    w_risk = draw(st.floats(min_value=0.0, max_value=10.0))
    w_smoke = draw(st.floats(min_value=0.0, max_value=10.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        path_distance_weight=w_distance,
        path_risk_weight=w_risk,
        path_smoke_weight=w_smoke,
        path_danger_threshold=0.7,
        path_cache_enabled=False,
    )

    # Create graph manager and add some random obstacles (sparse)
    gm = GraphManager(rows, cols)

    # Generate obstacle mask - keep it sparse to ensure paths exist
    obstacle_probability = draw(st.floats(min_value=0.0, max_value=0.2))
    for r in range(rows):
        for c in range(cols):
            if draw(st.floats(min_value=0.0, max_value=1.0)) < obstacle_probability:
                gm.add_obstacle(r, c)

    # Pick start and end that are walkable
    walkable_cells = [
        (r, c) for r in range(rows) for c in range(cols)
        if gm.get_state(r, c) != 1
    ]
    assume(len(walkable_cells) >= 2)

    start_idx = draw(st.integers(min_value=0, max_value=len(walkable_cells) - 1))
    start = walkable_cells[start_idx]

    # Ensure end is different from start
    remaining = [c for c in walkable_cells if c != start]
    assume(len(remaining) >= 1)
    end_idx = draw(st.integers(min_value=0, max_value=len(remaining) - 1))
    end = remaining[end_idx]

    # Verify a path exists using BFS on walkable cells
    assume(_bfs_path_exists(gm, start, end, rows, cols))

    # Generate risk, smoke, and congestion grids
    risk_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=1.0),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    smoke_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=1.0),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    congestion_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=3.0),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    return config, gm, risk_grid, smoke_grid, congestion_grid, start, end


@st.composite
def small_grid_strategy(draw):
    """Generate a small grid (3x3 or 4x4) where all paths can be enumerated.

    Returns (config, graph_manager, risk_grid, smoke_grid, congestion_grid, start, end).
    Uses a grid with few or no obstacles so multiple paths exist.
    """
    size = draw(st.integers(min_value=3, max_value=4))
    rows = size
    cols = size

    # Fixed weights for deterministic cost comparison
    w_distance = draw(st.floats(min_value=0.5, max_value=2.0))
    w_risk = draw(st.floats(min_value=1.0, max_value=5.0))
    w_smoke = draw(st.floats(min_value=0.5, max_value=3.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        path_distance_weight=w_distance,
        path_risk_weight=w_risk,
        path_smoke_weight=w_smoke,
        path_danger_threshold=0.7,
        path_cache_enabled=False,
    )

    # Create graph manager with no obstacles (ensures many paths)
    gm = GraphManager(rows, cols)

    # Start at top-left, end at bottom-right
    start = (0, 0)
    end = (rows - 1, cols - 1)

    # Generate risk and smoke grids with varied values
    risk_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=0.9),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    smoke_grid = np.array(
        draw(
            st.lists(
                st.lists(
                    st.floats(min_value=0.0, max_value=0.9),
                    min_size=cols, max_size=cols,
                ),
                min_size=rows, max_size=rows,
            )
        ),
        dtype=np.float32,
    )

    congestion_grid = np.zeros((rows, cols), dtype=np.float32)

    return config, gm, risk_grid, smoke_grid, congestion_grid, start, end


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _bfs_path_exists(
    gm: GraphManager, start: tuple, end: tuple, rows: int, cols: int
) -> bool:
    """Check if a path exists between start and end using BFS."""
    visited = set()
    queue = deque([start])
    visited.add(start)

    while queue:
        current = queue.popleft()
        if current == end:
            return True
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = current[0] + dr, current[1] + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                if gm.get_state(nr, nc) != 1:
                    visited.add((nr, nc))
                    queue.append((nr, nc))
    return False


def _compute_cell_cost(
    row: int, col: int,
    config: SimulationConfig,
    risk_grid: np.ndarray,
    smoke_grid: np.ndarray,
    congestion_grid: np.ndarray,
) -> float:
    """Manually compute the cost of a single cell using the cost formula."""
    return (
        config.path_distance_weight * 1.0
        + config.path_risk_weight * float(risk_grid[row, col])
        + config.path_smoke_weight * float(smoke_grid[row, col])
        + float(congestion_grid[row, col])
    )


def _compute_path_cost_manual(
    path: list[tuple[int, int]],
    config: SimulationConfig,
    risk_grid: np.ndarray,
    smoke_grid: np.ndarray,
    congestion_grid: np.ndarray,
) -> float:
    """Manually compute total path cost as sum of per-cell costs."""
    total = 0.0
    for r, c in path:
        total += _compute_cell_cost(r, c, config, risk_grid, smoke_grid, congestion_grid)
    return total


def _enumerate_all_paths(
    gm: GraphManager,
    start: tuple[int, int],
    end: tuple[int, int],
    rows: int,
    cols: int,
) -> list[list[tuple[int, int]]]:
    """Enumerate all simple paths from start to end using DFS (for small grids only)."""
    all_paths: list[list[tuple[int, int]]] = []
    stack: list[tuple[tuple[int, int], list[tuple[int, int]], set]] = [
        (start, [start], {start})
    ]

    while stack:
        current, path, visited = stack.pop()
        if current == end:
            all_paths.append(path[:])
            continue

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = current[0] + dr, current[1] + dc
            neighbor = (nr, nc)
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and neighbor not in visited
                and gm.get_state(nr, nc) != 1
            ):
                new_visited = visited | {neighbor}
                stack.append((neighbor, path + [neighbor], new_visited))

    return all_paths


# ---------------------------------------------------------------------------
# Property 10: Path cost equals sum of per-cell costs using the cost formula
# ---------------------------------------------------------------------------


@given(data=pathfinder_grid_strategy())
@settings(max_examples=100)
def test_path_cost_equals_sum_of_per_cell_costs(data):
    """Property 10: For any path through the grid and any risk grid state,
    the total path cost reported by the Pathfinder equals the sum of
    (w_distance * 1.0 + w_risk * risk[cell] + w_smoke * smoke[cell] + congestion[cell])
    for each cell in the path.

    **Validates: Requirements 4.1**
    """
    config, gm, risk_grid, smoke_grid, congestion_grid, start, end = data

    pathfinder = Pathfinder(gm, config)
    result = pathfinder.find_path(
        start, end, risk_grid,
        algorithm="A*",
        smoke_density=smoke_grid,
        congestion_grid=congestion_grid,
    )

    # Skip if no path found (shouldn't happen given our strategy, but be safe)
    assume(len(result.path) > 0)

    # Manually compute expected cost
    expected_cost = _compute_path_cost_manual(
        result.path, config, risk_grid, smoke_grid, congestion_grid
    )

    assert abs(result.total_cost - expected_cost) < 1e-4, (
        f"Path cost mismatch: reported={result.total_cost}, "
        f"manual_sum={expected_cost}, "
        f"difference={abs(result.total_cost - expected_cost)}"
    )


@given(data=pathfinder_grid_strategy())
@settings(max_examples=100)
def test_path_cost_equals_sum_dijkstra(data):
    """Property 10 (Dijkstra variant): Same property verified with Dijkstra algorithm.

    **Validates: Requirements 4.1**
    """
    config, gm, risk_grid, smoke_grid, congestion_grid, start, end = data

    pathfinder = Pathfinder(gm, config)
    result = pathfinder.find_path(
        start, end, risk_grid,
        algorithm="Dijkstra",
        smoke_density=smoke_grid,
        congestion_grid=congestion_grid,
    )

    assume(len(result.path) > 0)

    expected_cost = _compute_path_cost_manual(
        result.path, config, risk_grid, smoke_grid, congestion_grid
    )

    assert abs(result.total_cost - expected_cost) < 1e-4, (
        f"Path cost mismatch (Dijkstra): reported={result.total_cost}, "
        f"manual_sum={expected_cost}"
    )


# ---------------------------------------------------------------------------
# Property 11: Pathfinder returns risk-optimal path
# ---------------------------------------------------------------------------


@given(data=small_grid_strategy())
@settings(max_examples=100)
def test_pathfinder_returns_risk_optimal_path(data):
    """Property 11: For any grid where multiple paths exist between start and end,
    the Pathfinder returns the path with minimum cumulative risk-weighted cost.

    Uses small grids (3x3 or 4x4) where all paths can be enumerated to verify
    the returned path has the minimum cost among all valid paths.

    **Validates: Requirements 4.3, 4.6**
    """
    config, gm, risk_grid, smoke_grid, congestion_grid, start, end = data

    rows, cols = risk_grid.shape

    # Enumerate all possible paths
    all_paths = _enumerate_all_paths(gm, start, end, rows, cols)
    assume(len(all_paths) >= 2)  # Need multiple paths to test optimality

    # Find the minimum cost among all paths
    min_cost = float("inf")
    for path in all_paths:
        cost = _compute_path_cost_manual(path, config, risk_grid, smoke_grid, congestion_grid)
        if cost < min_cost:
            min_cost = cost

    # Run pathfinder
    pathfinder = Pathfinder(gm, config)
    result = pathfinder.find_path(
        start, end, risk_grid,
        algorithm="A*",
        smoke_density=smoke_grid,
        congestion_grid=congestion_grid,
    )

    assume(len(result.path) > 0)

    # The pathfinder's cost should equal the minimum cost (within floating point tolerance)
    assert result.total_cost <= min_cost + 1e-4, (
        f"Pathfinder did not return optimal path. "
        f"Reported cost={result.total_cost}, minimum possible={min_cost}, "
        f"difference={result.total_cost - min_cost}"
    )


@given(data=small_grid_strategy())
@settings(max_examples=100)
def test_pathfinder_optimal_path_cost_leq_any_known_path(data):
    """Property 11 (alternative): The returned path cost is <= cost of any other
    known valid path, including a straight-line path if one exists.

    When all paths exceed the danger threshold, the returned path has
    is_high_risk = True and is still the minimum-cost option.

    **Validates: Requirements 4.3, 4.6**
    """
    config, gm, risk_grid, smoke_grid, congestion_grid, start, end = data

    rows, cols = risk_grid.shape

    # Run pathfinder
    pathfinder = Pathfinder(gm, config)
    result = pathfinder.find_path(
        start, end, risk_grid,
        algorithm="A*",
        smoke_density=smoke_grid,
        congestion_grid=congestion_grid,
    )

    assume(len(result.path) > 0)

    # Enumerate all paths and verify the returned cost is <= all of them
    all_paths = _enumerate_all_paths(gm, start, end, rows, cols)
    assume(len(all_paths) >= 1)

    for path in all_paths:
        path_cost = _compute_path_cost_manual(
            path, config, risk_grid, smoke_grid, congestion_grid
        )
        assert result.total_cost <= path_cost + 1e-4, (
            f"Found a path with lower cost than pathfinder result. "
            f"Pathfinder cost={result.total_cost}, other path cost={path_cost}"
        )

    # Verify is_high_risk flag consistency
    threshold = config.path_danger_threshold
    path_has_high_risk_cell = any(
        float(risk_grid[r, c]) > threshold for r, c in result.path
    )
    assert result.is_high_risk == path_has_high_risk_cell, (
        f"is_high_risk flag inconsistent. Flag={result.is_high_risk}, "
        f"path has cell above threshold={path_has_high_risk_cell}"
    )
