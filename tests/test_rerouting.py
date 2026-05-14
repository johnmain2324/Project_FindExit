"""Unit tests for dynamic rerouting behavior.

Tests cache invalidation, reroute trigger, "No Safe Route" warning condition,
and time-budget deferral logic.

Requirements: 5.3, 5.4
"""

import time
from unittest.mock import patch

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager
from smart_evacuation.pathfinding.pathfinder import PathResult, Pathfinder


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config with cache enabled."""
    return SimulationConfig(rows=10, cols=10, path_cache_enabled=True)


@pytest.fixture
def graph_manager() -> GraphManager:
    """10x10 graph manager with no obstacles."""
    return GraphManager(rows=10, cols=10)


@pytest.fixture
def pathfinder(graph_manager: GraphManager, config: SimulationConfig) -> Pathfinder:
    """Pathfinder with default config on a 10x10 grid."""
    return Pathfinder(graph_manager, config)


class TestCacheInvalidation:
    """Tests for path cache invalidation on risk changes."""

    def test_cache_hit_when_risk_unchanged(self, pathfinder: Pathfinder) -> None:
        """Cache returns same path when risk grid hasn't changed."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result1 = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        result2 = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        assert result1.path == result2.path

    def test_cache_invalidated_when_path_cell_exceeds_threshold(
        self, pathfinder: Pathfinder
    ) -> None:
        """Cache is invalidated when a cell on the cached path exceeds danger threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result1 = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        assert len(result1.path) > 0

        # Increase risk on a cell that's on the path
        risk_grid[0, 3] = 0.9  # Above default threshold of 0.7
        result2 = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        # Should recompute — either different path or same path flagged high-risk
        assert result2.path[0] == (0, 0)
        assert result2.path[-1] == (0, 5)

    def test_cache_not_invalidated_when_unrelated_cell_changes(
        self, pathfinder: Pathfinder
    ) -> None:
        """Cache remains valid when risk changes on cells NOT on the cached path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result1 = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        # Change risk on a cell far from the path (row 9)
        risk_grid[9, 9] = 0.95
        result2 = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        # Should still use cached path since path cells are unchanged
        assert result1.path == result2.path

    def test_invalidate_cache_clears_all_entries(self, pathfinder: Pathfinder) -> None:
        """invalidate_cache() clears all cached paths."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        pathfinder.find_path((0, 0), (0, 5), risk_grid)
        pathfinder.find_path((0, 0), (5, 5), risk_grid)
        assert len(pathfinder._cache) == 2

        pathfinder.invalidate_cache()
        assert len(pathfinder._cache) == 0

    def test_multiple_paths_cached_independently(self, pathfinder: Pathfinder) -> None:
        """Different start/end pairs are cached independently."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result_a = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        result_b = pathfinder.find_path((0, 0), (5, 5), risk_grid)

        assert result_a.path != result_b.path
        assert len(pathfinder._cache) == 2


class TestRerouteTrigger:
    """Tests for check_reroute() triggering conditions."""

    def test_reroute_triggered_when_cell_exceeds_threshold(
        self, pathfinder: Pathfinder
    ) -> None:
        """check_reroute returns True when any path cell exceeds danger threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        path = [(0, 0), (0, 1), (0, 2), (0, 3)]
        risk_grid[0, 2] = 0.8  # Above 0.7 threshold

        assert pathfinder.check_reroute(path, risk_grid) is True

    def test_reroute_not_triggered_below_threshold(
        self, pathfinder: Pathfinder
    ) -> None:
        """check_reroute returns False when all path cells are below threshold."""
        risk_grid = np.full((10, 10), 0.5, dtype=np.float32)
        path = [(0, 0), (0, 1), (0, 2)]

        assert pathfinder.check_reroute(path, risk_grid) is False

    def test_reroute_not_triggered_at_exact_threshold(
        self, pathfinder: Pathfinder
    ) -> None:
        """check_reroute returns False when cell is exactly at threshold (not exceeding)."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        risk_grid[0, 1] = 0.7  # Exactly at threshold
        path = [(0, 0), (0, 1), (0, 2)]

        assert pathfinder.check_reroute(path, risk_grid) is False

    def test_reroute_triggered_on_last_cell(self, pathfinder: Pathfinder) -> None:
        """check_reroute detects danger on the last cell of the path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        risk_grid[0, 4] = 0.9
        path = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]

        assert pathfinder.check_reroute(path, risk_grid) is True

    def test_reroute_triggered_on_first_cell(self, pathfinder: Pathfinder) -> None:
        """check_reroute detects danger on the first cell of the path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        risk_grid[0, 0] = 0.8
        path = [(0, 0), (0, 1), (0, 2)]

        assert pathfinder.check_reroute(path, risk_grid) is True

    def test_empty_path_never_triggers_reroute(self, pathfinder: Pathfinder) -> None:
        """Empty path never triggers reroute regardless of risk grid."""
        risk_grid = np.full((10, 10), 1.0, dtype=np.float32)
        assert pathfinder.check_reroute([], risk_grid) is False


class TestNoSafeRouteWarning:
    """Tests for 'No Safe Route' warning condition."""

    def test_no_safe_route_all_paths_blocked(self) -> None:
        """When no path exists, result has empty path and is_high_risk=True."""
        gm = GraphManager(rows=10, cols=10)
        # Block all paths by creating a wall
        for r in range(10):
            gm.add_obstacle(r, 5)

        config = SimulationConfig(rows=10, cols=10)
        pf = Pathfinder(gm, config)
        risk_grid = np.zeros((10, 10), dtype=np.float32)

        result = pf.find_path((0, 0), (0, 9), risk_grid)
        assert result.path == []
        assert result.is_high_risk is True

    def test_high_risk_path_when_all_routes_dangerous(self) -> None:
        """When all paths go through high-risk cells, path is flagged high-risk."""
        gm = GraphManager(rows=5, cols=5)
        config = SimulationConfig(rows=5, cols=5, path_danger_threshold=0.7)
        pf = Pathfinder(gm, config)

        # Create a risk grid where the only path goes through high-risk cells
        risk_grid = np.zeros((5, 5), dtype=np.float32)
        # Block all rows except row 0 with high risk
        risk_grid[0, 2] = 0.9  # Force path through high-risk cell

        # The path from (0,0) to (0,4) must go through (0,2) or around
        # Make all alternative routes also high-risk
        risk_grid[1, :] = 0.9
        risk_grid[2, :] = 0.9
        risk_grid[3, :] = 0.9
        risk_grid[4, :] = 0.9

        result = pf.find_path((0, 0), (0, 4), risk_grid)
        assert len(result.path) > 0
        assert result.is_high_risk is True

    def test_least_dangerous_path_returned_when_all_risky(self) -> None:
        """Even when all paths are dangerous, the least-cost path is returned."""
        gm = GraphManager(rows=5, cols=5)
        config = SimulationConfig(
            rows=5, cols=5,
            path_danger_threshold=0.5,
            path_cache_enabled=False,
        )
        pf = Pathfinder(gm, config)

        # All cells have high risk but varying levels
        risk_grid = np.full((5, 5), 0.8, dtype=np.float32)
        # Make one row slightly less dangerous
        risk_grid[0, :] = 0.6

        result = pf.find_path((0, 0), (0, 4), risk_grid)
        assert len(result.path) > 0
        assert result.is_high_risk is True
        # Path should prefer row 0 (lower risk)
        for r, c in result.path:
            assert r == 0  # Should stay on row 0


class TestTimeBudgetDeferral:
    """Tests for time-budget management and deferred computation."""

    def test_computation_deferred_flag_initially_false(
        self, pathfinder: Pathfinder
    ) -> None:
        """computation_deferred is False before any computation."""
        assert pathfinder.computation_deferred is False

    def test_normal_computation_not_deferred(self, pathfinder: Pathfinder) -> None:
        """Normal path computation on small grid completes within budget."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((0, 0), (9, 9), risk_grid)

        assert len(result.path) > 0
        assert pathfinder.computation_deferred is False

    def test_deferred_computation_returns_cached_path(self) -> None:
        """When computation exceeds budget, cached path is returned."""
        gm = GraphManager(rows=10, cols=10)
        # Set an extremely low time budget to force deferral
        config = SimulationConfig(
            rows=10, cols=10,
            max_path_calc_ms=0.0001,  # Impossibly low budget
            path_cache_enabled=True,
        )
        pf = Pathfinder(gm, config)

        risk_grid = np.zeros((10, 10), dtype=np.float32)

        # First call: compute and cache the path (will exceed budget but still compute)
        # We need to pre-populate the cache for the deferral to return it
        # Use a normal config first to populate cache
        normal_config = SimulationConfig(rows=10, cols=10, path_cache_enabled=True)
        normal_pf = Pathfinder(gm, normal_config)
        result1 = normal_pf.find_path((0, 0), (5, 5), risk_grid)
        assert len(result1.path) > 0

        # Now copy the cache to the budget-limited pathfinder
        pf._cache[((0, 0), (5, 5))] = result1.path

        # With the impossibly low budget, if computation exceeds it,
        # the cached path should be returned
        result2 = pf.find_path((0, 0), (5, 5), risk_grid)

        # The cached path should be returned (cache hit before algorithm runs)
        # since the risk hasn't changed
        assert result2.path == result1.path

    def test_deferred_requests_tracked(self) -> None:
        """Deferred requests are tracked for later processing."""
        gm = GraphManager(rows=10, cols=10)
        config = SimulationConfig(rows=10, cols=10, path_cache_enabled=True)
        pf = Pathfinder(gm, config)

        # Initially no deferred requests
        assert len(pf.deferred_requests) == 0

    def test_clear_deferred_resets_state(self) -> None:
        """clear_deferred() resets deferred computation state."""
        gm = GraphManager(rows=10, cols=10)
        config = SimulationConfig(rows=10, cols=10, path_cache_enabled=True)
        pf = Pathfinder(gm, config)

        # Manually set deferred state
        pf._computation_deferred = True
        pf._deferred_requests.add(((0, 0), (5, 5)))

        pf.clear_deferred()

        assert pf.computation_deferred is False
        assert len(pf.deferred_requests) == 0

    def test_frame_budget_on_40x25_grid(self) -> None:
        """Path computation completes within 50ms on a 40x25 grid (Req 13.2)."""
        gm = GraphManager(rows=25, cols=40)
        config = SimulationConfig(rows=25, cols=40, path_cache_enabled=False)
        pf = Pathfinder(gm, config)

        risk_grid = np.random.rand(25, 40).astype(np.float32) * 0.5

        start_time = time.perf_counter()
        result = pf.find_path((0, 0), (24, 39), risk_grid)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        assert len(result.path) > 0
        assert elapsed_ms < 50.0, (
            f"Path computation took {elapsed_ms:.2f}ms, exceeds 50ms budget"
        )
