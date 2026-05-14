"""Risk-aware pathfinding wrapping the existing GraphManager.

Implements A*, Dijkstra, and BFS algorithms with a cost function that
incorporates risk scores, smoke density, and congestion penalties.

The path cost formula per cell:
    path_cost(cell) = w_distance * 1.0
                    + w_risk * risk_grid[cell]
                    + w_smoke * smoke_density[cell]
                    + congestion_cost(cell)

When risk_grid is all zeros, behavior matches the original GraphManager
pathfinding (backward-compatible).
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager


@dataclass
class PathResult:
    """Result of a risk-aware path computation.

    Attributes
    ----------
    path : list[tuple[int, int]]
        Ordered list of (row, col) cells from start to end. Empty if no path exists.
    total_cost : float
        Cumulative cost of the path using the weighted cost function.
    is_high_risk : bool
        True if no path exists with all cells below the danger threshold.
        The returned path is still the least-dangerous option.
    algorithm_used : str
        Name of the algorithm used ("A*", "Dijkstra", or "BFS").
    """

    path: list[tuple[int, int]] = field(default_factory=list)
    total_cost: float = 0.0
    is_high_risk: bool = False
    algorithm_used: str = "A*"


class Pathfinder:
    """Risk-aware pathfinding wrapping the existing GraphManager.

    Implements its own cost-aware A*/Dijkstra/BFS using the risk_grid directly,
    operating on the grid's walkability state. The GraphManager is used only for
    legacy mode (find_path_legacy).

    Parameters
    ----------
    graph_manager : GraphManager
        The existing graph-based pathfinding engine (used for legacy mode).
    config : SimulationConfig
        Central configuration providing path weight parameters.
    """

    # 4-connected directions: up, down, left, right
    _DIRECTIONS: list[tuple[int, int]] = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def __init__(self, graph_manager: GraphManager, config: SimulationConfig) -> None:
        self._gm = graph_manager
        self.config = config
        self._cache: dict[tuple[tuple[int, int], tuple[int, int]], list[tuple[int, int]]] = {}
        self._cache_risk_snapshot: np.ndarray | None = None
        self._deferred_requests: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        self._computation_deferred: bool = False

    def find_path(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        risk_grid: np.ndarray,
        algorithm: str = "A*",
        smoke_density: np.ndarray | None = None,
        congestion_grid: np.ndarray | None = None,
    ) -> PathResult:
        """Find a risk-aware path from start to end.

        Parameters
        ----------
        start : tuple[int, int]
            Starting cell (row, col).
        end : tuple[int, int]
            Destination cell (row, col).
        risk_grid : np.ndarray
            Float32 array of shape (rows, cols) with risk scores (0.0–1.0).
        algorithm : str
            Algorithm to use: "A*", "Dijkstra", or "BFS". Default is "A*".
        smoke_density : np.ndarray | None
            Optional float32 array of shape (rows, cols) with smoke density (0.0–1.0).
            If None, smoke component is assumed to be already incorporated in risk_grid.
        congestion_grid : np.ndarray | None
            Optional float32 array of shape (rows, cols) with congestion costs.
            If None, congestion cost is zero.

        Returns
        -------
        PathResult
            Contains the path, total cost, high-risk flag, and algorithm used.
        """
        rows, cols = risk_grid.shape

        # Validate start and end positions
        if not self._in_bounds(start[0], start[1], rows, cols):
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)
        if not self._in_bounds(end[0], end[1], rows, cols):
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)

        # Check walkability of start and end
        if not self._is_walkable(start[0], start[1]):
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)
        if not self._is_walkable(end[0], end[1]):
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)

        # Build smoke and congestion arrays
        smoke = smoke_density if smoke_density is not None else np.zeros((rows, cols), dtype=np.float32)
        congestion = congestion_grid if congestion_grid is not None else np.zeros((rows, cols), dtype=np.float32)

        # Check cache
        cache_key = (start, end)
        if self.config.path_cache_enabled and cache_key in self._cache:
            cached_path = self._cache[cache_key]
            # Verify cached path is still valid (no cell exceeds danger threshold)
            if not self._path_exceeds_threshold(cached_path, risk_grid):
                total_cost = self._compute_path_cost(cached_path, risk_grid, smoke, congestion)
                return PathResult(
                    path=cached_path,
                    total_cost=total_cost,
                    is_high_risk=False,
                    algorithm_used=algorithm,
                )

        # Run pathfinding algorithm with time budget
        start_time = time.perf_counter()
        deadline_ms = self.config.max_path_calc_ms

        if algorithm == "BFS":
            path = self._bfs(start, end, rows, cols, risk_grid, smoke, congestion)
        else:
            # A* and Dijkstra both use priority queue; A* adds heuristic
            use_heuristic = algorithm == "A*"
            path = self._astar(start, end, rows, cols, risk_grid, smoke, congestion, use_heuristic)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # If computation exceeded frame budget, defer to next frame
        if elapsed_ms > deadline_ms:
            self._computation_deferred = True
            self._deferred_requests.add(cache_key)
            # Return previous cached path if available, otherwise empty
            if cache_key in self._cache:
                cached_path = self._cache[cache_key]
                total_cost = self._compute_path_cost(cached_path, risk_grid, smoke, congestion)
                is_high_risk = self._path_exceeds_threshold(cached_path, risk_grid)
                return PathResult(
                    path=cached_path,
                    total_cost=total_cost,
                    is_high_risk=is_high_risk,
                    algorithm_used=algorithm,
                )
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)

        self._computation_deferred = False

        if not path:
            return PathResult(path=[], total_cost=0.0, is_high_risk=True, algorithm_used=algorithm)

        # Compute total cost
        total_cost = self._compute_path_cost(path, risk_grid, smoke, congestion)

        # Determine if path is high-risk
        is_high_risk = self._path_exceeds_threshold(path, risk_grid)

        # Cache the result
        if self.config.path_cache_enabled:
            self._cache[cache_key] = path

        return PathResult(
            path=path,
            total_cost=total_cost,
            is_high_risk=is_high_risk,
            algorithm_used=algorithm,
        )

    def check_reroute(
        self, current_path: list[tuple[int, int]], risk_grid: np.ndarray
    ) -> bool:
        """Return True if any cell on current_path exceeds the danger threshold.

        Parameters
        ----------
        current_path : list[tuple[int, int]]
            The current evacuation path to check.
        risk_grid : np.ndarray
            Current risk scores per cell.

        Returns
        -------
        bool
            True if rerouting is needed (any cell exceeds threshold).
        """
        return self._path_exceeds_threshold(current_path, risk_grid)

    def invalidate_cache(self) -> None:
        """Clear cached paths. Called when risk grid changes significantly."""
        self._cache.clear()
        self._cache_risk_snapshot = None

    @property
    def computation_deferred(self) -> bool:
        """Return True if the last path computation was deferred due to time budget."""
        return self._computation_deferred

    @property
    def deferred_requests(self) -> set[tuple[tuple[int, int], tuple[int, int]]]:
        """Return the set of (start, end) pairs awaiting deferred computation."""
        return self._deferred_requests

    def clear_deferred(self) -> None:
        """Clear deferred computation state after processing."""
        self._deferred_requests.clear()
        self._computation_deferred = False

    def find_path_legacy(
        self, start: tuple, end: tuple, algorithm: str = "A*"
    ) -> list | None:
        """Backward-compatible wrapper — delegates to GraphManager.find_safe_path.

        Parameters
        ----------
        start : tuple
            Starting cell (row, col).
        end : tuple
            Destination cell (row, col).
        algorithm : str
            Algorithm to use: "A*", "Dijkstra", or "BFS".

        Returns
        -------
        list | None
            List of (row, col) tuples, or None if no path exists.
        """
        return self._gm.find_safe_path(start, end, algorithm=algorithm)

    # ------------------------------------------------------------------
    # Internal pathfinding algorithms
    # ------------------------------------------------------------------

    def _astar(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        rows: int,
        cols: int,
        risk_grid: np.ndarray,
        smoke: np.ndarray,
        congestion: np.ndarray,
        use_heuristic: bool = True,
    ) -> list[tuple[int, int]]:
        """A* / Dijkstra pathfinding with risk-aware cost function.

        When use_heuristic is False, this becomes Dijkstra's algorithm.
        Ties are broken by preferring lower cumulative risk.

        The priority queue uses a 4-tuple (f_cost, cumulative_risk, counter, node):
        - f_cost = g_cost + heuristic (A*) or just g_cost (Dijkstra)
        - cumulative_risk breaks ties: among equal-cost paths, prefer lower risk
        - counter ensures deterministic ordering when f_cost and risk are equal
        """
        # Priority queue: (f_cost, cumulative_risk, counter, node)
        # counter is used to break ties deterministically
        counter = 0
        # g_cost[node] = cost from start to node
        g_cost: dict[tuple[int, int], float] = {start: 0.0}
        # cumulative risk for tie-breaking
        g_risk: dict[tuple[int, int], float] = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

        h = self._heuristic(start, end) if use_heuristic else 0.0
        # (f_cost, cumulative_risk, counter, node)
        open_set: list[tuple[float, float, int, tuple[int, int]]] = [
            (h, 0.0, counter, start)
        ]

        closed_set: set[tuple[int, int]] = set()

        while open_set:
            _, cum_risk, _, current = heapq.heappop(open_set)

            if current == end:
                return self._reconstruct_path(came_from, end)

            if current in closed_set:
                continue
            closed_set.add(current)

            for dr, dc in self._DIRECTIONS:
                nr, nc = current[0] + dr, current[1] + dc
                neighbor = (nr, nc)

                if not self._in_bounds(nr, nc, rows, cols):
                    continue
                if neighbor in closed_set:
                    continue
                if not self._is_walkable(nr, nc):
                    continue

                # Compute step cost for moving to neighbor using the weighted
                # cost formula: w_dist*1 + w_risk*risk + w_smoke*smoke + congestion
                step_cost = self._cell_cost(nr, nc, risk_grid, smoke, congestion)
                tentative_g = g_cost[current] + step_cost
                neighbor_risk = cum_risk + float(risk_grid[nr, nc])

                # Accept if we haven't visited or found a cheaper path.
                # Tie-break: when costs are equal, prefer lower cumulative risk.
                # This ensures risk-optimal paths among equal-cost alternatives.
                if neighbor not in g_cost or tentative_g < g_cost[neighbor] or (
                    tentative_g == g_cost[neighbor] and neighbor_risk < g_risk[neighbor]
                ):
                    g_cost[neighbor] = tentative_g
                    g_risk[neighbor] = neighbor_risk
                    came_from[neighbor] = current
                    h = self._heuristic(neighbor, end) if use_heuristic else 0.0
                    counter += 1
                    heapq.heappush(
                        open_set, (tentative_g + h, neighbor_risk, counter, neighbor)
                    )

        # No path found
        return []

    def _bfs(  # pylint: disable=too-many-arguments
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        rows: int,
        cols: int,
        risk_grid: np.ndarray,  # noqa: ARG002 — accepted for interface consistency
        smoke: np.ndarray,  # noqa: ARG002
        congestion: np.ndarray,  # noqa: ARG002
    ) -> list[tuple[int, int]]:
        """BFS pathfinding — finds shortest path by hop count (ignores costs).

        For BFS, we find the shortest path by number of cells, then compute
        cost afterward. This maintains backward compatibility with the BFS
        algorithm selection.

        Note: risk_grid, smoke, and congestion parameters are accepted for
        interface consistency but not used in BFS (cost is computed afterward).
        """
        _ = risk_grid, smoke, congestion  # Suppress unused warnings
        queue: deque[tuple[int, int]] = deque([start])
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}

        while queue:
            current = queue.popleft()

            if current == end:
                return self._reconstruct_path(came_from, end)

            for dr, dc in self._DIRECTIONS:
                nr, nc = current[0] + dr, current[1] + dc
                neighbor = (nr, nc)

                if not self._in_bounds(nr, nc, rows, cols):
                    continue
                if neighbor in came_from:
                    continue
                if not self._is_walkable(nr, nc):
                    continue

                came_from[neighbor] = current
                queue.append(neighbor)

        # No path found
        return []

    # ------------------------------------------------------------------
    # Cost computation helpers
    # ------------------------------------------------------------------

    def _cell_cost(
        self,
        row: int,
        col: int,
        risk_grid: np.ndarray,
        smoke: np.ndarray,
        congestion: np.ndarray,
    ) -> float:
        """Compute the cost of traversing a single cell.

        cost = w_distance * 1.0 + w_risk * risk_grid[r,c]
             + w_smoke * smoke[r,c] + congestion[r,c]
        """
        return (
            self.config.path_distance_weight * 1.0
            + self.config.path_risk_weight * float(risk_grid[row, col])
            + self.config.path_smoke_weight * float(smoke[row, col])
            + float(congestion[row, col])
        )

    def _compute_path_cost(
        self,
        path: list[tuple[int, int]],
        risk_grid: np.ndarray,
        smoke: np.ndarray,
        congestion: np.ndarray,
    ) -> float:
        """Compute total cost for a complete path."""
        total = 0.0
        for r, c in path:
            total += self._cell_cost(r, c, risk_grid, smoke, congestion)
        return total

    def _path_exceeds_threshold(
        self, path: list[tuple[int, int]], risk_grid: np.ndarray
    ) -> bool:
        """Check if any cell in the path exceeds the danger threshold."""
        threshold = self.config.path_danger_threshold
        for r, c in path:
            if float(risk_grid[r, c]) > threshold:
                return True
        return False

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _heuristic(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        """Manhattan distance heuristic scaled by minimum possible cell cost.

        Scaling by path_distance_weight ensures the heuristic is admissible:
        it never overestimates the true cost since the minimum cost to traverse
        any cell is exactly path_distance_weight * 1.0 (when risk, smoke, and
        congestion are all zero).
        """
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1])) * self.config.path_distance_weight

    def _in_bounds(self, row: int, col: int, rows: int, cols: int) -> bool:
        """Check if (row, col) is within grid bounds."""
        return 0 <= row < rows and 0 <= col < cols

    def _is_walkable(self, row: int, col: int) -> bool:
        """Check if a cell is walkable using the GraphManager's matrix.

        A cell is walkable if its state is not OBSTACLE (1).
        Fire cells (3) are walkable but costly. Exit cells (2) are walkable.
        """
        state = self._gm.get_state(row, col)
        return state != 1 and state != -1

    @staticmethod
    def _reconstruct_path(
        came_from: dict[tuple[int, int], tuple[int, int] | None],
        end: tuple[int, int],
    ) -> list[tuple[int, int]]:
        """Reconstruct path from came_from map."""
        path: list[tuple[int, int]] = []
        current: tuple[int, int] | None = end
        while current is not None:
            path.append(current)
            current = came_from[current]
        path.reverse()
        return path
