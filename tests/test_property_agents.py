"""Property-based tests for the multi-agent evacuation system (Properties 14–17).

Tests occupancy grid consistency, congestion speed reduction, bottleneck cost,
and agent evacuation at exit cells.

Testing framework: Hypothesis (as specified in design document).
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from smart_evacuation.agents.agent import Agent
from smart_evacuation.agents.agent_manager import AgentManager
from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.pathfinding.pathfinder import PathResult


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------


@st.composite
def agent_positions_strategy(draw):
    """Generate a grid and a set of agent positions for occupancy testing.

    Returns (config, rows, cols, positions) where positions is a list of
    (row, col) tuples within the grid bounds.
    """
    rows = draw(st.integers(min_value=5, max_value=15))
    cols = draw(st.integers(min_value=5, max_value=15))

    num_agents = draw(st.integers(min_value=1, max_value=30))

    positions = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=rows - 1),
                st.integers(min_value=0, max_value=cols - 1),
            ),
            min_size=num_agents,
            max_size=num_agents,
        )
    )

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        agent_max_count=200,
        agent_default_speed=1.0,
        agent_congestion_capacity=3,
        agent_congestion_penalty=2.0,
    )

    return config, rows, cols, positions


@st.composite
def congestion_strategy(draw):
    """Generate agents at the same cell with varying occupancy for speed testing.

    Returns (config, rows, cols, position, occupancy, base_speed, penalty).
    """
    rows = draw(st.integers(min_value=5, max_value=10))
    cols = draw(st.integers(min_value=5, max_value=10))

    position = (
        draw(st.integers(min_value=0, max_value=rows - 1)),
        draw(st.integers(min_value=0, max_value=cols - 1)),
    )

    occupancy = draw(st.integers(min_value=2, max_value=15))
    base_speed = draw(st.floats(min_value=0.5, max_value=3.0))
    penalty = draw(st.floats(min_value=0.1, max_value=5.0))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        agent_max_count=200,
        agent_default_speed=base_speed,
        agent_congestion_capacity=3,
        agent_congestion_penalty=penalty,
    )

    return config, rows, cols, position, occupancy, base_speed, penalty


@st.composite
def bottleneck_strategy(draw):
    """Generate cells with occupancy above and below the capacity threshold.

    Returns (config, rows, cols, cell, occupancy_above, occupancy_below, capacity, penalty).
    """
    rows = draw(st.integers(min_value=5, max_value=10))
    cols = draw(st.integers(min_value=5, max_value=10))

    capacity = draw(st.integers(min_value=1, max_value=10))
    penalty = draw(st.floats(min_value=0.1, max_value=5.0))

    cell = (
        draw(st.integers(min_value=0, max_value=rows - 1)),
        draw(st.integers(min_value=0, max_value=cols - 1)),
    )

    occupancy_above = draw(st.integers(min_value=capacity + 1, max_value=capacity + 10))
    occupancy_below = draw(st.integers(min_value=0, max_value=capacity))

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        agent_max_count=200,
        agent_default_speed=1.0,
        agent_congestion_capacity=capacity,
        agent_congestion_penalty=penalty,
    )

    return config, rows, cols, cell, occupancy_above, occupancy_below, capacity, penalty


@st.composite
def exit_evacuation_strategy(draw):
    """Generate agents placed at exit positions for evacuation testing.

    Returns (config, rows, cols, exit_positions, agent_at_exit_positions, agent_not_at_exit_positions).
    """
    rows = draw(st.integers(min_value=5, max_value=10))
    cols = draw(st.integers(min_value=5, max_value=10))

    # Generate 1-3 exit positions
    num_exits = draw(st.integers(min_value=1, max_value=3))
    exit_positions = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=rows - 1),
                st.integers(min_value=0, max_value=cols - 1),
            ),
            min_size=num_exits,
            max_size=num_exits,
            unique=True,
        )
    )

    # Generate agents at exit positions
    num_at_exit = draw(st.integers(min_value=1, max_value=5))
    agent_at_exit_positions = [
        draw(st.sampled_from(exit_positions)) for _ in range(num_at_exit)
    ]

    # Generate agents NOT at exit positions
    num_not_at_exit = draw(st.integers(min_value=0, max_value=3))
    non_exit_positions = []
    for _ in range(num_not_at_exit):
        pos = draw(
            st.tuples(
                st.integers(min_value=0, max_value=rows - 1),
                st.integers(min_value=0, max_value=cols - 1),
            )
        )
        assume(pos not in exit_positions)
        non_exit_positions.append(pos)

    config = SimulationConfig(
        rows=rows,
        cols=cols,
        agent_max_count=200,
        agent_default_speed=1.0,
        agent_congestion_capacity=3,
        agent_congestion_penalty=2.0,
    )

    return config, rows, cols, exit_positions, agent_at_exit_positions, non_exit_positions


# ---------------------------------------------------------------------------
# Property 14: Occupancy grid is consistent with agent positions
# ---------------------------------------------------------------------------


@given(data=agent_positions_strategy())
@settings(max_examples=100)
def test_occupancy_grid_matches_agent_positions(data):
    """Property 14: For any set of active (non-evacuated) agents, the occupancy
    grid value at each cell equals the exact count of agents whose current
    position is that cell, and the sum of all occupancy grid values equals the
    total number of active agents.

    **Validates: Requirements 7.4**
    """
    config, rows, cols, positions = data

    manager = AgentManager(config)
    manager.initialize(rows, cols)
    manager.spawn_agents(positions)

    occupancy = manager.get_occupancy_grid()

    # Verify each cell count matches the number of agents at that position
    expected = np.zeros((rows, cols), dtype=np.int32)
    for pos in positions:
        expected[pos[0], pos[1]] += 1

    np.testing.assert_array_equal(
        occupancy,
        expected,
        err_msg="Occupancy grid does not match agent position counts",
    )

    # Verify sum equals total active agents
    active_count = len([a for a in manager.agents if not a.evacuated])
    assert occupancy.sum() == active_count, (
        f"Occupancy sum {occupancy.sum()} != active agent count {active_count}"
    )


# ---------------------------------------------------------------------------
# Property 15: Congestion reduces speed proportionally to occupancy
# ---------------------------------------------------------------------------


@given(data=congestion_strategy())
@settings(max_examples=100)
def test_congestion_reduces_speed_proportionally(data):
    """Property 15: For any cell with occupancy count exceeding 1, the effective
    movement speed for agents in that cell is reduced proportionally:
    effective_speed = base_speed / (1 + penalty * (occupancy - 1)).

    **Validates: Requirements 7.3**
    """
    config, rows, cols, position, occupancy, base_speed, penalty = data

    manager = AgentManager(config)
    manager.initialize(rows, cols)

    # Spawn 'occupancy' agents at the same position
    positions = [position] * occupancy
    manager.spawn_agents(positions)

    # Give the first agent a long path so we can observe movement
    agent = manager.agents[0]
    r, c = position
    # Create a path going right (or wrapping within bounds)
    path_cells = []
    for i in range(1, 20):
        next_col = (c + i) % cols
        path_cells.append((r, next_col))
    agent.path = path_cells.copy()

    # Compute expected effective speed
    expected_effective_speed = base_speed / (1.0 + penalty * (occupancy - 1))
    expected_cells_to_move = math.ceil(expected_effective_speed)

    # Move the agent
    manager._move_agent(agent)

    # Verify the agent moved the expected number of cells
    cells_moved = len(path_cells) - len(agent.path)
    assert cells_moved == expected_cells_to_move, (
        f"Agent moved {cells_moved} cells but expected {expected_cells_to_move}. "
        f"base_speed={base_speed}, occupancy={occupancy}, penalty={penalty}, "
        f"effective_speed={expected_effective_speed}"
    )


# ---------------------------------------------------------------------------
# Property 16: Bottleneck cells have increased path cost
# ---------------------------------------------------------------------------


@given(data=bottleneck_strategy())
@settings(max_examples=100)
def test_bottleneck_cells_have_increased_cost(data):
    """Property 16: For any cell whose occupancy exceeds the configured capacity
    threshold, that cell is flagged as a bottleneck and the get_congestion_cost()
    returns a higher cost for that cell than for an identical cell below the
    threshold.

    **Validates: Requirements 7.5**
    """
    config, rows, cols, cell, occupancy_above, occupancy_below, capacity, penalty = data

    # Test with occupancy above threshold
    manager_above = AgentManager(config)
    manager_above.initialize(rows, cols)
    manager_above.spawn_agents([cell] * occupancy_above)

    cost_above = manager_above.get_congestion_cost(cell[0], cell[1])
    bottlenecks = manager_above.get_bottleneck_cells()

    # Cell should be flagged as bottleneck
    assert cell in bottlenecks, (
        f"Cell {cell} with occupancy {occupancy_above} > capacity {capacity} "
        f"should be a bottleneck"
    )

    # Cost should be positive (excess * penalty)
    expected_cost_above = float(occupancy_above - capacity) * penalty
    assert abs(cost_above - expected_cost_above) < 1e-6, (
        f"Cost above threshold: got {cost_above}, expected {expected_cost_above}"
    )

    # Test with occupancy below threshold
    manager_below = AgentManager(config)
    manager_below.initialize(rows, cols)
    if occupancy_below > 0:
        manager_below.spawn_agents([cell] * occupancy_below)

    cost_below = manager_below.get_congestion_cost(cell[0], cell[1])
    bottlenecks_below = manager_below.get_bottleneck_cells()

    # Cell should NOT be a bottleneck
    assert cell not in bottlenecks_below, (
        f"Cell {cell} with occupancy {occupancy_below} <= capacity {capacity} "
        f"should NOT be a bottleneck"
    )

    # Cost below threshold should be zero
    assert cost_below == 0.0, (
        f"Cost below threshold should be 0.0, got {cost_below}"
    )

    # Cost above must be strictly greater than cost below
    assert cost_above > cost_below, (
        f"Cost above threshold ({cost_above}) should be > cost below ({cost_below})"
    )


# ---------------------------------------------------------------------------
# Property 17: Agent at exit is marked evacuated
# ---------------------------------------------------------------------------


@given(data=exit_evacuation_strategy())
@settings(max_examples=100)
def test_agent_at_exit_marked_evacuated(data):
    """Property 17: For any agent whose current position equals an exit cell,
    after the next AgentManager step, that agent's evacuated flag is True and it
    no longer appears in the active agent list or occupancy grid.

    **Validates: Requirements 7.6**
    """
    config, rows, cols, exit_positions, agent_at_exit_positions, non_exit_positions = data

    manager = AgentManager(config)
    manager.initialize(rows, cols)

    # Spawn agents at exit positions and non-exit positions
    all_positions = agent_at_exit_positions + non_exit_positions
    manager.spawn_agents(all_positions)

    # Create a mock pathfinder
    mock_pathfinder = MagicMock()
    mock_pathfinder.find_path.return_value = PathResult(
        path=[],
        total_cost=float("inf"),
        is_high_risk=True,
        algorithm_used="A*",
    )

    risk_grid = np.zeros((rows, cols), dtype=np.float32)

    # Step the manager
    manager.step(mock_pathfinder, risk_grid, exit_positions)

    # Verify agents that were at exit positions are now evacuated
    num_at_exit = len(agent_at_exit_positions)
    for i in range(num_at_exit):
        agent = manager.agents[i]
        assert agent.evacuated is True, (
            f"Agent {agent.id} at exit position {agent_at_exit_positions[i]} "
            f"should be evacuated after step"
        )

    # Verify agents NOT at exit positions are NOT evacuated
    for i in range(num_at_exit, len(all_positions)):
        agent = manager.agents[i]
        assert agent.evacuated is False, (
            f"Agent {agent.id} at non-exit position {non_exit_positions[i - num_at_exit]} "
            f"should NOT be evacuated"
        )

    # Verify evacuated agents do not appear in occupancy grid
    occupancy = manager.get_occupancy_grid()
    for pos in agent_at_exit_positions:
        # The occupancy at exit cells should only count non-evacuated agents there
        non_evac_at_pos = sum(
            1 for a in manager.agents
            if not a.evacuated and a.position == pos
        )
        assert occupancy[pos[0], pos[1]] == non_evac_at_pos, (
            f"Occupancy at exit {pos} should be {non_evac_at_pos} "
            f"(only non-evacuated agents), got {occupancy[pos[0], pos[1]]}"
        )

    # Verify total occupancy equals remaining active agents
    active_agents = [a for a in manager.agents if not a.evacuated]
    assert occupancy.sum() == len(active_agents), (
        f"Total occupancy {occupancy.sum()} != active agents {len(active_agents)}"
    )
