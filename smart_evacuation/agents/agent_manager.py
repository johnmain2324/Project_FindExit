"""AgentManager coordinates multiple evacuation agents with congestion handling.

Manages agent spawning, movement along paths, occupancy tracking, congestion
penalties, bottleneck detection, and evacuation completion.

Congestion formula:
    effective_speed = base_speed / (1 + congestion_penalty * (occupancy - 1))

Agents move ceil(effective_speed) cells per step along their path.
"""

from __future__ import annotations

import math

import numpy as np

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.pathfinding.pathfinder import Pathfinder

from smart_evacuation.agents.agent import Agent, AgentStats


class AgentManager:
    """Coordinates multiple evacuation agents with congestion handling.

    Parameters
    ----------
    config : SimulationConfig
        Central configuration providing agent parameters.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._agents: list[Agent] = []
        self._next_id: int = 0
        self._rows: int = 0
        self._cols: int = 0
        self._occupancy_grid: np.ndarray = np.zeros((0, 0), dtype=np.int32)
        self._bottleneck_mask: np.ndarray = np.zeros((0, 0), dtype=bool)

    def initialize(self, rows: int, cols: int) -> None:
        """Initialize the manager with grid dimensions.

        Parameters
        ----------
        rows : int
            Number of rows in the grid.
        cols : int
            Number of columns in the grid.
        """
        self._rows = rows
        self._cols = cols
        self._occupancy_grid = np.zeros((rows, cols), dtype=np.int32)
        self._bottleneck_mask = np.zeros((rows, cols), dtype=bool)

    def spawn_agents(
        self,
        positions: list[tuple[int, int]],
        speeds: list[float] | None = None,
    ) -> None:
        """Create agents at given positions with optional custom speeds.

        Enforces the agent_max_count limit. Agents beyond the limit are not spawned.

        Parameters
        ----------
        positions : list[tuple[int, int]]
            List of (row, col) starting positions for each agent.
        speeds : list[float] | None
            Optional list of movement speeds. If None, all agents use
            config.agent_default_speed.
        """
        max_count = self.config.agent_max_count
        current_count = len(self._agents)
        available_slots = max(0, max_count - current_count)

        # Limit to available slots
        positions_to_spawn = positions[:available_slots]

        for i, pos in enumerate(positions_to_spawn):
            speed = (
                speeds[i] if speeds is not None and i < len(speeds)
                else self.config.agent_default_speed
            )
            agent = Agent(
                id=self._next_id,
                position=pos,
                speed=speed,
                path=[],
                evacuated=False,
                floor=0,
            )
            self._agents.append(agent)
            self._next_id += 1

        # Update occupancy grid after spawning
        self._update_occupancy_grid()

    def step(
        self,
        pathfinder: Pathfinder,
        risk_grid: np.ndarray,
        exit_positions: list[tuple[int, int]],
    ) -> None:
        """Advance all agents one time step along their paths.

        For each non-evacuated agent:
        1. If agent has no path or path is empty, compute path to nearest exit.
        2. Move agent along path based on effective speed (considering congestion).
        3. If agent reaches an exit cell, mark as evacuated.
        4. Update occupancy grid after all movements.

        Parameters
        ----------
        pathfinder : Pathfinder
            The pathfinding engine for computing routes.
        risk_grid : np.ndarray
            Current risk scores per cell (float32, shape (rows, cols)).
        exit_positions : list[tuple[int, int]]
            List of (row, col) exit cell positions.
        """
        if not exit_positions:
            return

        for agent in self._agents:
            if agent.evacuated:
                continue

            # Check if already at an exit
            if agent.position in exit_positions:
                agent.evacuated = True
                agent.path = []
                continue

            # Compute path if needed
            if not agent.path:
                path = self._find_nearest_exit_path(
                    agent, pathfinder, risk_grid, exit_positions
                )
                if path:
                    # Remove the starting position from path if it matches current
                    if path and path[0] == agent.position:
                        path = path[1:]
                    agent.path = path

            # Move agent along path
            if agent.path:
                self._move_agent(agent)

            # Check if agent reached an exit after moving
            if agent.position in exit_positions:
                agent.evacuated = True
                agent.path = []

        # Update occupancy grid after all movements
        self._update_occupancy_grid()

    def get_occupancy_grid(self) -> np.ndarray:
        """Return a copy of the occupancy grid (int32).

        Returns
        -------
        np.ndarray
            Array of shape (rows, cols) with agent count per cell.
        """
        return self._occupancy_grid.copy()

    def get_bottleneck_cells(self) -> list[tuple[int, int]]:
        """Return list of (row, col) where occupancy exceeds congestion capacity.

        Returns
        -------
        list[tuple[int, int]]
            Cells that are bottlenecks.
        """
        rows, cols = np.where(self._bottleneck_mask)
        return list(zip(rows.tolist(), cols.tolist()))

    def get_stats(self) -> AgentStats:
        """Return current evacuation statistics.

        Returns
        -------
        AgentStats
            Snapshot of total, evacuated, remaining, bottleneck count,
            and average path length.
        """
        total = len(self._agents)
        evacuated = sum(1 for a in self._agents if a.evacuated)
        remaining = total - evacuated

        bottleneck_count = int(self._bottleneck_mask.sum())

        # Average path length for active agents
        active_agents = [a for a in self._agents if not a.evacuated]
        if active_agents:
            avg_path_length = sum(len(a.path) for a in active_agents) / len(
                active_agents
            )
        else:
            avg_path_length = 0.0

        return AgentStats(
            total=total,
            evacuated=evacuated,
            remaining=remaining,
            bottleneck_count=bottleneck_count,
            avg_path_length=avg_path_length,
        )

    def get_congestion_cost(self, row: int, col: int) -> float:
        """Return additional path cost based on occupancy at a cell.

        The congestion cost is proportional to how much the occupancy exceeds
        the capacity threshold. Cells at or below capacity have zero cost.

        Parameters
        ----------
        row : int
            Row index.
        col : int
            Column index.

        Returns
        -------
        float
            Additional cost for pathfinding at this cell.
        """
        if row < 0 or row >= self._rows or col < 0 or col >= self._cols:
            return 0.0

        occupancy = int(self._occupancy_grid[row, col])
        capacity = self.config.agent_congestion_capacity

        if occupancy <= capacity:
            return 0.0

        # Cost increases with excess occupancy
        excess = occupancy - capacity
        return float(excess) * self.config.agent_congestion_penalty

    @property
    def agents(self) -> list[Agent]:
        """Return the list of all agents (including evacuated)."""
        return self._agents

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_nearest_exit_path(
        self,
        agent: Agent,
        pathfinder: Pathfinder,
        risk_grid: np.ndarray,
        exit_positions: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Find path to the nearest reachable exit.

        Tries each exit and returns the path with the lowest total cost.
        """
        best_path: list[tuple[int, int]] = []
        best_cost = float("inf")

        for exit_pos in exit_positions:
            result = pathfinder.find_path(
                start=agent.position,
                end=exit_pos,
                risk_grid=risk_grid,
            )
            if result.path and result.total_cost < best_cost:
                best_path = result.path
                best_cost = result.total_cost

        return best_path

    def _move_agent(self, agent: Agent) -> None:
        """Move an agent along its path based on effective speed.

        effective_speed = base_speed / (1 + penalty * (occupancy - 1))
        Agent moves ceil(effective_speed) cells per step.
        """
        row, col = agent.position
        occupancy = int(self._occupancy_grid[row, col])

        # Compute effective speed with congestion penalty
        if occupancy > 1:
            effective_speed = agent.speed / (
                1.0 + self.config.agent_congestion_penalty * (occupancy - 1)
            )
        else:
            effective_speed = agent.speed

        # Number of cells to move this step
        cells_to_move = math.ceil(effective_speed)

        # Move along path
        for _ in range(cells_to_move):
            if not agent.path:
                break
            agent.position = agent.path.pop(0)

    def _update_occupancy_grid(self) -> None:
        """Rebuild the occupancy grid from current agent positions."""
        if self._rows == 0 or self._cols == 0:
            return

        self._occupancy_grid = np.zeros(
            (self._rows, self._cols), dtype=np.int32
        )

        for agent in self._agents:
            if not agent.evacuated:
                r, c = agent.position
                if 0 <= r < self._rows and 0 <= c < self._cols:
                    self._occupancy_grid[r, c] += 1

        # Update bottleneck mask
        self._bottleneck_mask = (
            self._occupancy_grid > self.config.agent_congestion_capacity
        )
