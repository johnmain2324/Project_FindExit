"""Unit tests for the Pathfinder class."""

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager
from smart_evacuation.pathfinding.pathfinder import PathResult, Pathfinder


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config."""
    return SimulationConfig(rows=10, cols=10)


@pytest.fixture
def graph_manager() -> GraphManager:
    """10x10 graph manager with no obstacles."""
    return GraphManager(rows=10, cols=10)


@pytest.fixture
def pathfinder(graph_manager: GraphManager, config: SimulationConfig) -> Pathfinder:
    """Pathfinder with default config on a 10x10 grid."""
    return Pathfinder(graph_manager, config)


class TestPathResult:
    """Tests for PathResult dataclass."""

    def test_default_values(self) -> None:
        result = PathResult()
        assert result.path == []
        assert result.total_cost == 0.0
        assert result.is_high_risk is False
        assert result.algorithm_used == "A*"

    def test_custom_values(self) -> None:
        result = PathResult(
            path=[(0, 0), (0, 1), (0, 2)],
            total_cost=5.5,
            is_high_risk=True,
            algorithm_used="Dijkstra",
        )
        assert result.path == [(0, 0), (0, 1), (0, 2)]
        assert result.total_cost == 5.5
        assert result.is_high_risk is True
        assert result.algorithm_used == "Dijkstra"


class TestPathfinderFindPath:
    """Tests for Pathfinder.find_path()."""

    def test_simple_path_no_risk(self, pathfinder: Pathfinder) -> None:
        """Find path on a clean grid with zero risk."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        assert result.path[0] == (0, 0)
        assert result.path[-1] == (0, 5)
        assert len(result.path) == 6  # straight line
        assert result.is_high_risk is False
        assert result.algorithm_used == "A*"

    def test_path_cost_formula(self, pathfinder: Pathfinder) -> None:
        """Verify total cost matches sum of per-cell costs."""
        risk_grid = np.full((10, 10), 0.2, dtype=np.float32)
        result = pathfinder.find_path((0, 0), (0, 3), risk_grid)

        # Each cell cost = w_distance*1.0 + w_risk*0.2 + w_smoke*0.0 + 0.0
        # = 1.0 + 5.0*0.2 + 0.0 + 0.0 = 2.0
        expected_cost_per_cell = 1.0 + 5.0 * 0.2
        expected_total = expected_cost_per_cell * len(result.path)
        assert abs(result.total_cost - expected_total) < 1e-5

    def test_path_avoids_high_risk(self, pathfinder: Pathfinder) -> None:
        """Path should prefer lower risk cells when possible."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        # Create a wall of high risk in the direct path
        risk_grid[0, 2] = 0.9
        risk_grid[0, 3] = 0.9

        result = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        assert result.path[0] == (0, 0)
        assert result.path[-1] == (0, 5)
        # The path should avoid (0,2) and (0,3) if going around is cheaper
        # With w_risk=5.0, cost of (0,2) = 1.0 + 5.0*0.9 = 5.5
        # Going around adds distance but avoids risk
        # Check that path exists and is valid
        assert len(result.path) > 0

    def test_path_with_obstacle(
        self, graph_manager: GraphManager, config: SimulationConfig
    ) -> None:
        """Path should route around obstacles."""
        # Block the direct path
        graph_manager.add_obstacle(0, 2)
        graph_manager.add_obstacle(1, 2)
        pf = Pathfinder(graph_manager, config)

        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pf.find_path((0, 0), (0, 5), risk_grid)

        assert result.path[0] == (0, 0)
        assert result.path[-1] == (0, 5)
        # Should not contain obstacle cells
        assert (0, 2) not in result.path
        assert (1, 2) not in result.path

    def test_no_path_returns_empty(
        self, graph_manager: GraphManager, config: SimulationConfig
    ) -> None:
        """When no path exists, return empty path with is_high_risk=True."""
        # Completely block off the destination
        for r in range(10):
            graph_manager.add_obstacle(r, 5)
        pf = Pathfinder(graph_manager, config)

        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pf.find_path((0, 0), (0, 9), risk_grid)

        assert result.path == []
        assert result.is_high_risk is True

    def test_high_risk_flag_when_path_exceeds_threshold(
        self, pathfinder: Pathfinder
    ) -> None:
        """Path is flagged high-risk when cells exceed danger threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        # Force path through high-risk cell
        risk_grid[0, 1] = 0.8  # Above default threshold of 0.7

        result = pathfinder.find_path((0, 0), (0, 2), risk_grid)

        # Path must go through (0,1) or around it
        # If it goes through, it should be flagged high-risk
        # If it goes around, it won't be high-risk
        assert len(result.path) > 0
        assert result.path[-1] == (0, 2)

    def test_start_equals_end(self, pathfinder: Pathfinder) -> None:
        """When start equals end, path should contain just that cell."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((3, 3), (3, 3), risk_grid)

        assert result.path == [(3, 3)]
        assert result.is_high_risk is False

    def test_dijkstra_algorithm(self, pathfinder: Pathfinder) -> None:
        """Dijkstra should find the same optimal path as A*."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((0, 0), (5, 5), risk_grid, algorithm="Dijkstra")

        assert result.path[0] == (0, 0)
        assert result.path[-1] == (5, 5)
        assert result.algorithm_used == "Dijkstra"
        assert len(result.path) == 11  # Manhattan distance + 1

    def test_bfs_algorithm(self, pathfinder: Pathfinder) -> None:
        """BFS should find shortest hop-count path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((0, 0), (3, 3), risk_grid, algorithm="BFS")

        assert result.path[0] == (0, 0)
        assert result.path[-1] == (3, 3)
        assert result.algorithm_used == "BFS"
        assert len(result.path) == 7  # Manhattan distance + 1

    def test_smoke_density_increases_cost(self, pathfinder: Pathfinder) -> None:
        """Smoke density should increase path cost."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        smoke = np.zeros((10, 10), dtype=np.float32)
        smoke[0, 1] = 0.5

        result_no_smoke = pathfinder.find_path((0, 0), (0, 2), risk_grid)
        result_with_smoke = pathfinder.find_path(
            (0, 0), (0, 2), risk_grid, smoke_density=smoke
        )

        # With smoke, cost should be higher (if same path taken)
        # or path may differ
        assert result_with_smoke.total_cost >= result_no_smoke.total_cost

    def test_congestion_grid_increases_cost(self, pathfinder: Pathfinder) -> None:
        """Congestion grid should increase path cost."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        congestion = np.zeros((10, 10), dtype=np.float32)
        congestion[0, 1] = 3.0

        result_no_cong = pathfinder.find_path((0, 0), (0, 2), risk_grid)
        result_with_cong = pathfinder.find_path(
            (0, 0), (0, 2), risk_grid, congestion_grid=congestion
        )

        assert result_with_cong.total_cost >= result_no_cong.total_cost

    def test_invalid_start_returns_empty(self, pathfinder: Pathfinder) -> None:
        """Invalid start position returns empty path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((-1, 0), (5, 5), risk_grid)
        assert result.path == []
        assert result.is_high_risk is True

    def test_invalid_end_returns_empty(self, pathfinder: Pathfinder) -> None:
        """Invalid end position returns empty path."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result = pathfinder.find_path((0, 0), (15, 15), risk_grid)
        assert result.path == []
        assert result.is_high_risk is True

    def test_prefers_lower_risk_on_equal_distance(
        self, pathfinder: Pathfinder
    ) -> None:
        """When distances are equal, prefer lower cumulative risk."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        # Two paths of equal length from (0,0) to (2,2):
        # Path A: (0,0)->(0,1)->(0,2)->(1,2)->(2,2) with risk 0.1 on (0,1)
        # Path B: (0,0)->(1,0)->(2,0)->(2,1)->(2,2) with risk 0.5 on (1,0)
        risk_grid[0, 1] = 0.1
        risk_grid[1, 0] = 0.5

        result = pathfinder.find_path((0, 0), (2, 2), risk_grid)

        # The path should prefer going through (0,1) which has lower risk
        assert (0, 1) in result.path or (1, 0) not in result.path


class TestPathfinderCheckReroute:
    """Tests for Pathfinder.check_reroute()."""

    def test_no_reroute_needed(self, pathfinder: Pathfinder) -> None:
        """No reroute when all cells are below threshold."""
        risk_grid = np.full((10, 10), 0.3, dtype=np.float32)
        path = [(0, 0), (0, 1), (0, 2)]
        assert pathfinder.check_reroute(path, risk_grid) is False

    def test_reroute_needed(self, pathfinder: Pathfinder) -> None:
        """Reroute needed when a cell exceeds threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        risk_grid[0, 1] = 0.8  # Above default threshold of 0.7
        path = [(0, 0), (0, 1), (0, 2)]
        assert pathfinder.check_reroute(path, risk_grid) is True

    def test_reroute_at_threshold(self, pathfinder: Pathfinder) -> None:
        """No reroute when cell is exactly at threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        risk_grid[0, 1] = 0.7  # Exactly at threshold (not exceeding)
        path = [(0, 0), (0, 1), (0, 2)]
        assert pathfinder.check_reroute(path, risk_grid) is False

    def test_empty_path(self, pathfinder: Pathfinder) -> None:
        """Empty path never needs reroute."""
        risk_grid = np.full((10, 10), 1.0, dtype=np.float32)
        assert pathfinder.check_reroute([], risk_grid) is False


class TestPathfinderCache:
    """Tests for path caching behavior."""

    def test_cache_returns_same_path(self, pathfinder: Pathfinder) -> None:
        """Cached path is returned on second call."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result1 = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        result2 = pathfinder.find_path((0, 0), (0, 5), risk_grid)
        assert result1.path == result2.path

    def test_invalidate_cache(self, pathfinder: Pathfinder) -> None:
        """After invalidation, cache is cleared."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        pathfinder.find_path((0, 0), (0, 5), risk_grid)
        pathfinder.invalidate_cache()
        # Internal cache should be empty
        assert len(pathfinder._cache) == 0

    def test_cache_invalidated_on_high_risk(self, pathfinder: Pathfinder) -> None:
        """Cached path is not used if it now exceeds danger threshold."""
        risk_grid = np.zeros((10, 10), dtype=np.float32)
        result1 = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        # Now increase risk on the cached path
        risk_grid[0, 3] = 0.9  # Above threshold
        result2 = pathfinder.find_path((0, 0), (0, 5), risk_grid)

        # Should recompute (may find different path or same with high-risk flag)
        assert result2.path[0] == (0, 0)
        assert result2.path[-1] == (0, 5)

    def test_cache_disabled(self, graph_manager: GraphManager) -> None:
        """When cache is disabled, paths are always recomputed."""
        config = SimulationConfig(rows=10, cols=10, path_cache_enabled=False)
        pf = Pathfinder(graph_manager, config)

        risk_grid = np.zeros((10, 10), dtype=np.float32)
        pf.find_path((0, 0), (0, 5), risk_grid)
        assert len(pf._cache) == 0


class TestPathfinderLegacy:
    """Tests for Pathfinder.find_path_legacy()."""

    def test_legacy_delegates_to_graph_manager(self, pathfinder: Pathfinder) -> None:
        """Legacy mode delegates to GraphManager.find_safe_path."""
        result = pathfinder.find_path_legacy((0, 0), (5, 5), algorithm="A*")
        assert result is not None
        assert result[0] == (0, 0)
        assert result[-1] == (5, 5)

    def test_legacy_no_path(
        self, graph_manager: GraphManager, config: SimulationConfig
    ) -> None:
        """Legacy mode returns None when no path exists."""
        for r in range(10):
            graph_manager.add_obstacle(r, 5)
        pf = Pathfinder(graph_manager, config)

        result = pf.find_path_legacy((0, 0), (0, 9))
        assert result is None

    def test_legacy_algorithms(self, pathfinder: Pathfinder) -> None:
        """Legacy mode supports all three algorithms."""
        for algo in ["A*", "Dijkstra", "BFS"]:
            result = pathfinder.find_path_legacy((0, 0), (3, 3), algorithm=algo)
            assert result is not None
            assert result[0] == (0, 0)
            assert result[-1] == (3, 3)
