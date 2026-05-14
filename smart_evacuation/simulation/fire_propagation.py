"""Fire propagation module for the smart evacuation system.

Implements dynamic fire spread across the simulation grid using configurable
parameters for burn probability, spread speed, and heat accumulation.
Fire spreads only to 4-connected adjacent walkable cells and never into obstacles.

The step() method does NOT check pause state itself — that responsibility belongs
to the caller (the simulation loop checks SimulationClock.is_paused before calling
step on any propagation module).
"""

import numpy as np

from smart_evacuation.core.config import SimulationConfig


class FirePropagationModule:
    """Spreads fire across the grid based on configurable parameters.

    Fire propagation uses numpy arrays for efficient grid operations.
    Each simulation step:
      1. Increment the internal step counter.
      2. Increase heat of all currently burning cells (capped at max_heat).
      3. If step_counter % fire_spread_speed == 0, evaluate spread to
         4-connected neighbors of fire cells.

    For spread evaluation, each walkable neighbor of a fire cell is ignited
    with probability fire_burn_probability. Obstacle cells are never ignited.

    Parameters
    ----------
    config : SimulationConfig
        Central configuration providing fire_spread_speed, fire_burn_probability,
        fire_max_heat, and fire_heat_increment.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._heat_grid: np.ndarray = np.array([], dtype=np.float32)
        self._fire_mask: np.ndarray = np.array([], dtype=bool)
        self._step_counter: int = 0

    def initialize(
        self, rows: int, cols: int, initial_fires: list[tuple[int, int]]
    ) -> None:
        """Set up grids and seed initial fire positions.

        Parameters
        ----------
        rows : int
            Number of rows in the simulation grid.
        cols : int
            Number of columns in the simulation grid.
        initial_fires : list[tuple[int, int]]
            List of (row, col) positions to ignite at initialization.
        """
        self._heat_grid = np.zeros((rows, cols), dtype=np.float32)
        self._fire_mask = np.zeros((rows, cols), dtype=bool)
        self._step_counter = 0

        for row, col in initial_fires:
            if 0 <= row < rows and 0 <= col < cols:
                self._fire_mask[row, col] = True
                self._heat_grid[row, col] = self.config.fire_heat_increment

    def step(self, obstacle_mask: np.ndarray) -> None:
        """Advance one time step of fire propagation.

        Each call:
          1. Increments the step counter.
          2. Increases heat of all fire cells by fire_heat_increment (capped).
          3. If step_counter % fire_spread_speed == 0, evaluates fire spread
             to 4-connected walkable neighbors.

        The caller is responsible for checking pause state (via SimulationClock)
        before calling this method. This method always advances when called.

        Parameters
        ----------
        obstacle_mask : np.ndarray
            Boolean array of shape (rows, cols) where True indicates an obstacle
            cell that fire cannot spread into.
        """
        self._step_counter += 1

        # Increase heat for all currently burning cells
        self._heat_grid[self._fire_mask] = np.minimum(
            self._heat_grid[self._fire_mask] + self.config.fire_heat_increment,
            self.config.fire_max_heat,
        )

        # Evaluate spread only every fire_spread_speed steps
        if self._step_counter % self.config.fire_spread_speed == 0:
            self._propagate(obstacle_mask)

    def _propagate(self, obstacle_mask: np.ndarray) -> None:
        """Evaluate fire spread to 4-connected neighbors of current fire cells.

        For each fire cell, checks up/down/left/right neighbors. A neighbor is
        eligible for ignition if it is:
          - Within grid bounds
          - Not already on fire
          - Not an obstacle cell

        Each eligible neighbor ignites with probability fire_burn_probability.
        """
        rows, cols = self._fire_mask.shape

        # --- Vectorized neighbor detection using array shifting ---
        # Instead of iterating over each fire cell, we shift the entire fire_mask
        # in 4 cardinal directions. The union of shifted masks gives all cells
        # that are adjacent to at least one fire cell. This is O(rows*cols) rather
        # than O(fire_cells * 4), and leverages numpy's optimized C operations.
        candidates = np.zeros_like(self._fire_mask)

        # Shift fire mask in 4 directions to find neighbors
        if rows > 1:
            candidates[1:, :] |= self._fire_mask[:-1, :]   # fire above -> candidate below
            candidates[:-1, :] |= self._fire_mask[1:, :]   # fire below -> candidate above
        if cols > 1:
            candidates[:, 1:] |= self._fire_mask[:, :-1]   # fire left -> candidate right
            candidates[:, :-1] |= self._fire_mask[:, 1:]   # fire right -> candidate left

        # Eligible: adjacent to fire, not already fire, not obstacle
        eligible = candidates & ~self._fire_mask & ~obstacle_mask

        # --- Stochastic ignition via vectorized random sampling ---
        # Generate a single random matrix for all cells and compare against
        # burn_probability. This avoids per-cell random calls and is much faster
        # for large grids. Only cells in the 'eligible' mask can actually ignite.
        if np.any(eligible):
            random_values = np.random.random(self._fire_mask.shape)
            new_fires = eligible & (random_values < self.config.fire_burn_probability)

            # Ignite new cells
            self._fire_mask |= new_fires
            # Set initial heat for newly ignited cells
            self._heat_grid[new_fires] = self.config.fire_heat_increment

    def get_heat_grid(self) -> np.ndarray:
        """Return current heat values (0.0–max_heat) per cell.

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with heat values.
            Non-fire cells have heat value 0.0.
        """
        return self._heat_grid.copy()

    def get_fire_mask(self) -> np.ndarray:
        """Return boolean mask of cells currently on fire.

        Returns
        -------
        np.ndarray
            Boolean array of shape (rows, cols) where True indicates fire.
        """
        return self._fire_mask.copy()

    def add_fire(self, row: int, col: int) -> None:
        """Manually ignite a cell (user tool).

        Sets the cell to fire state and assigns initial heat. If the cell is
        already on fire or out of bounds, this is a no-op.

        Parameters
        ----------
        row : int
            Row index of the cell to ignite.
        col : int
            Column index of the cell to ignite.
        """
        rows, cols = self._fire_mask.shape
        if 0 <= row < rows and 0 <= col < cols:
            self._fire_mask[row, col] = True
            if self._heat_grid[row, col] == 0.0:
                self._heat_grid[row, col] = self.config.fire_heat_increment

    def remove_fire(self, row: int, col: int) -> None:
        """Extinguish a cell (user tool).

        Removes fire state and resets heat to zero. If the cell is not on fire
        or out of bounds, this is a no-op.

        Parameters
        ----------
        row : int
            Row index of the cell to extinguish.
        col : int
            Column index of the cell to extinguish.
        """
        rows, cols = self._fire_mask.shape
        if 0 <= row < rows and 0 <= col < cols:
            self._fire_mask[row, col] = False
            self._heat_grid[row, col] = 0.0
