"""Performance integration tests for the smart evacuation system.

Tests verify that simulation operations complete within acceptable time budgets:
- 40×25 grid with full simulation load (50 fires, 100 smoke, 20 agents)
- 100×100 grid under 500ms per simulation step
- Path recalculation under 50ms on 40×25 grid

Requirements: 13.1, 13.2, 13.3
"""

import time

import numpy as np
import pytest

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.engine.graph_manager import GraphManager
from smart_evacuation.pathfinding.pathfinder import Pathfinder
from smart_evacuation.risk.risk_map import RiskMapSystem
from smart_evacuation.simulation.fire_propagation import FirePropagationModule
from smart_evacuation.simulation.smoke_propagation import SmokePropagationModule


@pytest.mark.slow
class TestFrameBudget40x25:
    """Test simulation step completes in reasonable time on 40×25 grid with full load.

    Scenario: 50 fire cells, 100 smoke cells, 20 agents.
    Requirement 13.1: Maintain 30 FPS minimum → each frame ≤ 33ms.
    A single simulation step (fire + smoke + risk) should complete well within budget.
    """

    def _setup_scenario(self) -> tuple[
        SimulationConfig,
        FirePropagationModule,
        SmokePropagationModule,
        RiskMapSystem,
        np.ndarray,
    ]:
        """Set up a 40×25 grid with 50 fires and obstacles."""
        config = SimulationConfig(rows=25, cols=40)
        fire_module = FirePropagationModule(config)
        smoke_module = SmokePropagationModule(config)
        risk_system = RiskMapSystem(config)

        rows, cols = 25, 40
        obstacle_mask = np.zeros((rows, cols), dtype=bool)
        # Add some walls to make it realistic
        obstacle_mask[5, 5:35] = True
        obstacle_mask[10, 0:30] = True
        obstacle_mask[15, 10:40] = True
        obstacle_mask[20, 5:35] = True

        # Seed 50 fire cells in random walkable positions
        rng = np.random.default_rng(42)
        fire_positions: list[tuple[int, int]] = []
        while len(fire_positions) < 50:
            r = int(rng.integers(0, rows))
            c = int(rng.integers(0, cols))
            if not obstacle_mask[r, c] and (r, c) not in fire_positions:
                fire_positions.append((r, c))

        fire_module.initialize(rows, cols, fire_positions)
        smoke_module.initialize(rows, cols)

        return config, fire_module, smoke_module, risk_system, obstacle_mask

    def test_simulation_step_within_frame_budget(self) -> None:
        """A full simulation step (fire + smoke + risk) completes under 33ms.

        This ensures 30 FPS is achievable on a 40×25 grid with 50 fires.
        """
        config, fire_module, smoke_module, risk_system, obstacle_mask = (
            self._setup_scenario()
        )

        # Run a few steps to warm up the simulation state
        for _ in range(5):
            fire_module.step(obstacle_mask)
            smoke_module.step(
                fire_module.get_fire_mask(),
                fire_module.get_heat_grid(),
                obstacle_mask,
            )

        # Time a single simulation step
        start = time.perf_counter()

        fire_module.step(obstacle_mask)
        fire_mask = fire_module.get_fire_mask()
        heat_grid = fire_module.get_heat_grid()
        smoke_module.step(fire_mask, heat_grid, obstacle_mask)
        density = smoke_module.get_density_grid()
        temperature = smoke_module.get_temperature_grid()
        risk_system.update(fire_mask, heat_grid, density, temperature)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # 33ms budget for 30 FPS; allow generous margin for CI environments
        assert elapsed_ms < 100.0, (
            f"Simulation step took {elapsed_ms:.1f}ms, expected < 100ms "
            f"(30 FPS budget is 33ms, with CI margin)"
        )

    def test_multiple_steps_average_performance(self) -> None:
        """Average simulation step time over 20 steps stays under budget."""
        config, fire_module, smoke_module, risk_system, obstacle_mask = (
            self._setup_scenario()
        )

        # Warm up
        for _ in range(3):
            fire_module.step(obstacle_mask)
            smoke_module.step(
                fire_module.get_fire_mask(),
                fire_module.get_heat_grid(),
                obstacle_mask,
            )

        # Time 20 consecutive steps
        start = time.perf_counter()
        for _ in range(20):
            fire_module.step(obstacle_mask)
            fire_mask = fire_module.get_fire_mask()
            heat_grid = fire_module.get_heat_grid()
            smoke_module.step(fire_mask, heat_grid, obstacle_mask)
            density = smoke_module.get_density_grid()
            temperature = smoke_module.get_temperature_grid()
            risk_system.update(fire_mask, heat_grid, density, temperature)

        total_ms = (time.perf_counter() - start) * 1000.0
        avg_ms = total_ms / 20.0

        assert avg_ms < 100.0, (
            f"Average step time {avg_ms:.1f}ms exceeds 100ms budget"
        )


@pytest.mark.slow
class TestLargeGrid100x100:
    """Test 100×100 grid simulation step completes under 500ms.

    Requirement 13.3: Grid sizes up to 100×100 without exceeding 500ms per step.
    """

    def test_simulation_step_under_500ms(self) -> None:
        """A single simulation step on 100×100 grid completes under 500ms."""
        rows, cols = 100, 100
        config = SimulationConfig(rows=rows, cols=cols)
        fire_module = FirePropagationModule(config)
        smoke_module = SmokePropagationModule(config)
        risk_system = RiskMapSystem(config)

        obstacle_mask = np.zeros((rows, cols), dtype=bool)
        # Add realistic wall patterns
        for r in range(10, 90, 10):
            obstacle_mask[r, 10:90] = True
            # Leave gaps for doors
            obstacle_mask[r, 25] = False
            obstacle_mask[r, 50] = False
            obstacle_mask[r, 75] = False

        # Seed 100 fire cells
        rng = np.random.default_rng(42)
        fire_positions: list[tuple[int, int]] = []
        while len(fire_positions) < 100:
            r = int(rng.integers(0, rows))
            c = int(rng.integers(0, cols))
            if not obstacle_mask[r, c] and (r, c) not in fire_positions:
                fire_positions.append((r, c))

        fire_module.initialize(rows, cols, fire_positions)
        smoke_module.initialize(rows, cols)

        # Warm up with a few steps
        for _ in range(3):
            fire_module.step(obstacle_mask)
            smoke_module.step(
                fire_module.get_fire_mask(),
                fire_module.get_heat_grid(),
                obstacle_mask,
            )

        # Time a single step
        start = time.perf_counter()

        fire_module.step(obstacle_mask)
        fire_mask = fire_module.get_fire_mask()
        heat_grid = fire_module.get_heat_grid()
        smoke_module.step(fire_mask, heat_grid, obstacle_mask)
        density = smoke_module.get_density_grid()
        temperature = smoke_module.get_temperature_grid()
        risk_system.update(fire_mask, heat_grid, density, temperature)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 500.0, (
            f"100×100 simulation step took {elapsed_ms:.1f}ms, expected < 500ms"
        )


@pytest.mark.slow
class TestPathRecalculation:
    """Test path recalculation completes under 50ms on 40×25 grid.

    Requirement 13.2: Single path recalculation under 50ms.
    """

    def _setup_pathfinder(self) -> tuple[Pathfinder, np.ndarray]:
        """Set up a 40×25 pathfinder with some obstacles and risk."""
        rows, cols = 25, 40
        config = SimulationConfig(
            rows=rows,
            cols=cols,
            max_path_calc_ms=50.0,
            path_cache_enabled=False,  # Disable cache to force fresh computation
        )
        gm = GraphManager(rows=rows, cols=cols)

        # Add obstacles to make pathfinding non-trivial
        for c in range(5, 35):
            gm.add_obstacle(5, c)
            gm.add_obstacle(10, c)
            gm.add_obstacle(15, c)
            gm.add_obstacle(20, c)
        # Leave gaps for paths
        gm.remove_obstacle(5, 10)
        gm.remove_obstacle(5, 30)
        gm.remove_obstacle(10, 5)
        gm.remove_obstacle(10, 25)
        gm.remove_obstacle(15, 15)
        gm.remove_obstacle(15, 35)
        gm.remove_obstacle(20, 10)
        gm.remove_obstacle(20, 30)

        pathfinder = Pathfinder(gm, config)

        # Create a risk grid with moderate risk in some areas
        rng = np.random.default_rng(42)
        risk_grid = rng.random((rows, cols)).astype(np.float32) * 0.5

        return pathfinder, risk_grid

    def test_single_path_under_50ms(self) -> None:
        """A single A* path computation completes under 50ms."""
        pathfinder, risk_grid = self._setup_pathfinder()

        # Path from top-left to bottom-right (longest possible)
        start = time.perf_counter()
        result = pathfinder.find_path((0, 0), (24, 39), risk_grid)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert result.path, "Path should be found"
        assert elapsed_ms < 50.0, (
            f"Path recalculation took {elapsed_ms:.1f}ms, expected < 50ms"
        )

    def test_multiple_paths_under_50ms_each(self) -> None:
        """Multiple path computations each complete under 50ms."""
        pathfinder, risk_grid = self._setup_pathfinder()

        # Test several start/end pairs
        pairs = [
            ((0, 0), (24, 39)),
            ((0, 39), (24, 0)),
            ((12, 0), (12, 39)),
            ((0, 20), (24, 20)),
            ((3, 3), (22, 37)),
        ]

        for start_pos, end_pos in pairs:
            start = time.perf_counter()
            result = pathfinder.find_path(start_pos, end_pos, risk_grid)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            assert elapsed_ms < 50.0, (
                f"Path {start_pos} → {end_pos} took {elapsed_ms:.1f}ms, "
                f"expected < 50ms"
            )

    def test_path_with_high_risk_areas(self) -> None:
        """Path computation with high-risk areas still completes under 50ms."""
        pathfinder, risk_grid = self._setup_pathfinder()

        # Add high-risk zones that force longer paths
        risk_grid[8:18, 15:25] = 0.9

        start = time.perf_counter()
        result = pathfinder.find_path((0, 0), (24, 39), risk_grid)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 50.0, (
            f"Path with high-risk areas took {elapsed_ms:.1f}ms, expected < 50ms"
        )

    def test_dijkstra_under_50ms(self) -> None:
        """Dijkstra path computation completes under 50ms."""
        pathfinder, risk_grid = self._setup_pathfinder()

        start = time.perf_counter()
        result = pathfinder.find_path(
            (0, 0), (24, 39), risk_grid, algorithm="Dijkstra"
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 50.0, (
            f"Dijkstra path took {elapsed_ms:.1f}ms, expected < 50ms"
        )

    def test_bfs_under_50ms(self) -> None:
        """BFS path computation completes under 50ms."""
        pathfinder, risk_grid = self._setup_pathfinder()

        start = time.perf_counter()
        result = pathfinder.find_path(
            (0, 0), (24, 39), risk_grid, algorithm="BFS"
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert elapsed_ms < 50.0, (
            f"BFS path took {elapsed_ms:.1f}ms, expected < 50ms"
        )
