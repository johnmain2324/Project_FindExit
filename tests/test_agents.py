"""Unit tests for the Agent dataclass and AgentManager.

Tests agent spawning, step movement, evacuation completion, congestion,
bottleneck detection, and stats calculation.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from smart_evacuation.agents import Agent, AgentManager, AgentStats
from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.pathfinding.pathfinder import PathResult


@pytest.fixture
def config() -> SimulationConfig:
    """Default simulation config."""
    return SimulationConfig(rows=10, cols=10)


@pytest.fixture
def manager(config: SimulationConfig) -> AgentManager:
    """AgentManager initialized with a 10x10 grid."""
    mgr = AgentManager(config)
    mgr.initialize(10, 10)
    return mgr


@pytest.fixture
def mock_pathfinder() -> MagicMock:
    """Mock pathfinder that returns a simple path."""
    pf = MagicMock()
    # Default: return a path from (0,0) to (0,9)
    pf.find_path.return_value = PathResult(
        path=[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 9)],
        total_cost=10.0,
        is_high_risk=False,
        algorithm_used="A*",
    )
    return pf


class TestAgentDataclass:
    """Tests for the Agent dataclass."""

    def test_agent_creation_defaults(self) -> None:
        agent = Agent(id=0, position=(5, 5), speed=1.0)
        assert agent.id == 0
        assert agent.position == (5, 5)
        assert agent.speed == 1.0
        assert agent.path == []
        assert agent.evacuated is False
        assert agent.floor == 0

    def test_agent_creation_with_all_fields(self) -> None:
        agent = Agent(
            id=42,
            position=(3, 7),
            speed=2.5,
            path=[(3, 8), (3, 9)],
            evacuated=True,
            floor=2,
        )
        assert agent.id == 42
        assert agent.position == (3, 7)
        assert agent.speed == 2.5
        assert agent.path == [(3, 8), (3, 9)]
        assert agent.evacuated is True
        assert agent.floor == 2


class TestAgentStats:
    """Tests for the AgentStats dataclass."""

    def test_stats_creation(self) -> None:
        stats = AgentStats(
            total=10, evacuated=3, remaining=7, bottleneck_count=2, avg_path_length=5.5
        )
        assert stats.total == 10
        assert stats.evacuated == 3
        assert stats.remaining == 7
        assert stats.bottleneck_count == 2
        assert stats.avg_path_length == 5.5


class TestAgentManagerSpawning:
    """Tests for agent spawning."""

    def test_spawn_single_agent(self, manager: AgentManager) -> None:
        manager.spawn_agents([(5, 5)])
        assert len(manager.agents) == 1
        assert manager.agents[0].position == (5, 5)
        assert manager.agents[0].speed == 1.0  # default speed

    def test_spawn_multiple_agents(self, manager: AgentManager) -> None:
        positions = [(0, 0), (1, 1), (2, 2)]
        manager.spawn_agents(positions)
        assert len(manager.agents) == 3
        for i, pos in enumerate(positions):
            assert manager.agents[i].position == pos

    def test_spawn_with_custom_speeds(self, manager: AgentManager) -> None:
        positions = [(0, 0), (1, 1)]
        speeds = [1.5, 2.0]
        manager.spawn_agents(positions, speeds)
        assert manager.agents[0].speed == 1.5
        assert manager.agents[1].speed == 2.0

    def test_spawn_unique_ids(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0), (1, 1), (2, 2)])
        ids = [a.id for a in manager.agents]
        assert len(set(ids)) == 3  # all unique

    def test_spawn_respects_max_count(self, config: SimulationConfig) -> None:
        config.agent_max_count = 5
        mgr = AgentManager(config)
        mgr.initialize(10, 10)
        positions = [(i, 0) for i in range(10)]
        mgr.spawn_agents(positions)
        assert len(mgr.agents) == 5

    def test_spawn_updates_occupancy_grid(self, manager: AgentManager) -> None:
        manager.spawn_agents([(3, 3), (3, 3), (5, 5)])
        grid = manager.get_occupancy_grid()
        assert grid[3, 3] == 2
        assert grid[5, 5] == 1


class TestAgentManagerOccupancy:
    """Tests for occupancy grid tracking."""

    def test_occupancy_grid_shape(self, manager: AgentManager) -> None:
        grid = manager.get_occupancy_grid()
        assert grid.shape == (10, 10)
        assert grid.dtype == np.int32

    def test_occupancy_grid_is_copy(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0)])
        grid = manager.get_occupancy_grid()
        grid[0, 0] = 999
        # Original should be unchanged
        assert manager.get_occupancy_grid()[0, 0] == 1

    def test_occupancy_sum_equals_active_agents(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0), (1, 1), (2, 2), (3, 3)])
        grid = manager.get_occupancy_grid()
        assert grid.sum() == 4


class TestAgentManagerCongestion:
    """Tests for congestion rules."""

    def test_congestion_cost_below_capacity(self, manager: AgentManager) -> None:
        # Capacity is 3 by default
        manager.spawn_agents([(5, 5), (5, 5)])
        cost = manager.get_congestion_cost(5, 5)
        assert cost == 0.0  # 2 agents, capacity is 3

    def test_congestion_cost_at_capacity(self, manager: AgentManager) -> None:
        manager.spawn_agents([(5, 5), (5, 5), (5, 5)])
        cost = manager.get_congestion_cost(5, 5)
        assert cost == 0.0  # exactly at capacity

    def test_congestion_cost_above_capacity(self, manager: AgentManager) -> None:
        # 5 agents at same cell, capacity=3, penalty=2.0
        manager.spawn_agents([(5, 5)] * 5)
        cost = manager.get_congestion_cost(5, 5)
        # excess = 5 - 3 = 2, cost = 2 * 2.0 = 4.0
        assert cost == 4.0

    def test_congestion_cost_empty_cell(self, manager: AgentManager) -> None:
        cost = manager.get_congestion_cost(0, 0)
        assert cost == 0.0

    def test_congestion_cost_out_of_bounds(self, manager: AgentManager) -> None:
        cost = manager.get_congestion_cost(-1, -1)
        assert cost == 0.0
        cost = manager.get_congestion_cost(100, 100)
        assert cost == 0.0


class TestAgentManagerBottlenecks:
    """Tests for bottleneck detection."""

    def test_no_bottlenecks_initially(self, manager: AgentManager) -> None:
        assert manager.get_bottleneck_cells() == []

    def test_bottleneck_detected(self, manager: AgentManager) -> None:
        # Capacity is 3, put 4 agents at same cell
        manager.spawn_agents([(5, 5)] * 4)
        bottlenecks = manager.get_bottleneck_cells()
        assert (5, 5) in bottlenecks

    def test_no_bottleneck_at_capacity(self, manager: AgentManager) -> None:
        manager.spawn_agents([(5, 5)] * 3)
        bottlenecks = manager.get_bottleneck_cells()
        assert (5, 5) not in bottlenecks


class TestAgentManagerMovement:
    """Tests for agent movement and evacuation."""

    def test_agent_moves_along_path(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0)])
        agent = manager.agents[0]
        agent.path = [(0, 1), (0, 2), (0, 3)]

        # With speed=1.0, agent moves ceil(1.0)=1 cell per step
        # Manually call _move_agent
        manager._move_agent(agent)
        assert agent.position == (0, 1)
        assert agent.path == [(0, 2), (0, 3)]

    def test_agent_evacuated_at_exit(
        self, manager: AgentManager, mock_pathfinder: MagicMock
    ) -> None:
        exit_positions = [(0, 9)]
        # Place agent at exit
        manager.spawn_agents([(0, 9)])
        risk_grid = np.zeros((10, 10), dtype=np.float32)

        manager.step(mock_pathfinder, risk_grid, exit_positions)

        assert manager.agents[0].evacuated is True

    def test_agent_evacuated_after_reaching_exit(
        self, manager: AgentManager, mock_pathfinder: MagicMock
    ) -> None:
        exit_positions = [(0, 2)]
        manager.spawn_agents([(0, 0)])
        agent = manager.agents[0]
        agent.path = [(0, 1), (0, 2)]
        risk_grid = np.zeros((10, 10), dtype=np.float32)

        # Agent speed=1.0, moves 1 cell per step
        manager.step(mock_pathfinder, risk_grid, exit_positions)
        assert agent.position == (0, 1)
        assert agent.evacuated is False

        manager.step(mock_pathfinder, risk_grid, exit_positions)
        assert agent.position == (0, 2)
        assert agent.evacuated is True

    def test_evacuated_agent_not_in_occupancy(
        self, manager: AgentManager, mock_pathfinder: MagicMock
    ) -> None:
        exit_positions = [(0, 1)]
        manager.spawn_agents([(0, 0)])
        agent = manager.agents[0]
        agent.path = [(0, 1)]
        risk_grid = np.zeros((10, 10), dtype=np.float32)

        manager.step(mock_pathfinder, risk_grid, exit_positions)
        assert agent.evacuated is True

        grid = manager.get_occupancy_grid()
        assert grid.sum() == 0

    def test_congestion_reduces_speed(self, manager: AgentManager) -> None:
        # Put 3 agents at same cell (occupancy=3), penalty=2.0
        # effective_speed = 1.0 / (1 + 2.0 * (3-1)) = 1.0 / 5.0 = 0.2
        # cells_to_move = ceil(0.2) = 1
        manager.spawn_agents([(5, 5)] * 3)
        agent = manager.agents[0]
        agent.path = [(5, 6), (5, 7), (5, 8)]

        manager._move_agent(agent)
        # Even with reduced speed, ceil ensures at least 1 cell movement
        assert agent.position == (5, 6)


class TestAgentManagerStats:
    """Tests for statistics calculation."""

    def test_stats_initial(self, manager: AgentManager) -> None:
        stats = manager.get_stats()
        assert stats.total == 0
        assert stats.evacuated == 0
        assert stats.remaining == 0
        assert stats.bottleneck_count == 0
        assert stats.avg_path_length == 0.0

    def test_stats_after_spawn(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0), (1, 1), (2, 2)])
        stats = manager.get_stats()
        assert stats.total == 3
        assert stats.evacuated == 0
        assert stats.remaining == 3

    def test_stats_after_evacuation(
        self, manager: AgentManager, mock_pathfinder: MagicMock
    ) -> None:
        exit_positions = [(0, 9)]
        manager.spawn_agents([(0, 0), (0, 9)])
        risk_grid = np.zeros((10, 10), dtype=np.float32)

        manager.step(mock_pathfinder, risk_grid, exit_positions)

        stats = manager.get_stats()
        assert stats.total == 2
        assert stats.evacuated == 1  # agent at (0,9) was at exit
        assert stats.remaining == 1

    def test_stats_avg_path_length(self, manager: AgentManager) -> None:
        manager.spawn_agents([(0, 0), (1, 1)])
        manager.agents[0].path = [(0, 1), (0, 2), (0, 3)]  # length 3
        manager.agents[1].path = [(1, 2)]  # length 1

        stats = manager.get_stats()
        assert stats.avg_path_length == 2.0  # (3 + 1) / 2

    def test_stats_bottleneck_count(self, manager: AgentManager) -> None:
        # Create two bottleneck cells
        manager.spawn_agents([(3, 3)] * 4 + [(7, 7)] * 5)
        stats = manager.get_stats()
        assert stats.bottleneck_count == 2


class TestAgentManagerInitialization:
    """Tests for initialization."""

    def test_initialize_sets_grid_dimensions(self, config: SimulationConfig) -> None:
        mgr = AgentManager(config)
        mgr.initialize(20, 30)
        grid = mgr.get_occupancy_grid()
        assert grid.shape == (20, 30)

    def test_no_agents_before_spawn(self, manager: AgentManager) -> None:
        assert len(manager.agents) == 0
        assert manager.get_occupancy_grid().sum() == 0
