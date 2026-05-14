"""Smoke propagation module for the smart evacuation system.

Implements dynamic smoke spread across the simulation grid. Smoke spreads
faster than fire (controlled by spread_rate_multiplier), with density and
temperature tracking per cell. A composite danger score is computed as a
weighted combination of density and temperature.

Smoke does NOT spread through obstacle cells. Density decays with Manhattan
distance from fire source cells.

The step() method does NOT check pause state itself — that responsibility belongs
to the caller (the simulation loop checks SimulationClock.is_paused before calling
step on any propagation module).
"""

from collections import deque

import numpy as np

from smart_evacuation.core.config import SimulationConfig


class SmokePropagationModule:
    """Spreads smoke faster than fire with density and temperature tracking.

    Smoke propagation uses BFS from fire cells to compute density and temperature
    grids. Each simulation step:
      1. Increment the internal step counter.
      2. If step_counter % effective_spread_interval == 0, recompute smoke
         grids based on current fire state.

    The effective spread interval is derived from fire_spread_speed divided by
    smoke_spread_rate_multiplier, ensuring smoke evaluates more frequently.

    Density at fire source = 1.0, decays by smoke_density_decay per cell
    (Manhattan distance). Temperature at fire source is derived from the heat
    grid, decays by smoke_temperature_decay per cell distance.

    Danger score = 0.6 * density + 0.4 * normalized_temperature, clamped to [0, 1].

    Parameters
    ----------
    config : SimulationConfig
        Central configuration providing smoke_spread_rate_multiplier,
        smoke_density_decay, and smoke_temperature_decay.
    """

    # Weights for danger score computation
    _DENSITY_WEIGHT: float = 0.6
    _TEMPERATURE_WEIGHT: float = 0.4
    # Maximum temperature for normalization (°C)
    _MAX_TEMPERATURE: float = 1000.0

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._density_grid: np.ndarray = np.array([], dtype=np.float32)
        self._temperature_grid: np.ndarray = np.array([], dtype=np.float32)
        self._danger_grid: np.ndarray = np.array([], dtype=np.float32)
        self._step_counter: int = 0

    def initialize(self, rows: int, cols: int) -> None:
        """Allocate grids with zeros.

        Parameters
        ----------
        rows : int
            Number of rows in the simulation grid.
        cols : int
            Number of columns in the simulation grid.
        """
        self._density_grid = np.zeros((rows, cols), dtype=np.float32)
        self._temperature_grid = np.zeros((rows, cols), dtype=np.float32)
        self._danger_grid = np.zeros((rows, cols), dtype=np.float32)
        self._step_counter = 0

    def step(
        self,
        fire_mask: np.ndarray,
        heat_grid: np.ndarray,
        obstacle_mask: np.ndarray,
    ) -> None:
        """Advance smoke propagation based on current fire state.

        Smoke evaluates spread more frequently than fire. The effective spread
        interval = max(1, fire_spread_speed / smoke_spread_rate_multiplier).

        Each evaluation recomputes smoke grids from scratch using BFS from
        all fire cells, respecting obstacles and applying decay.

        The caller is responsible for checking pause state (via SimulationClock)
        before calling this method. This method always advances when called.

        Parameters
        ----------
        fire_mask : np.ndarray
            Boolean array of shape (rows, cols) where True indicates fire.
        heat_grid : np.ndarray
            Float32 array of shape (rows, cols) with heat values per cell.
        obstacle_mask : np.ndarray
            Boolean array of shape (rows, cols) where True indicates an obstacle
            cell that smoke cannot spread into.
        """
        self._step_counter += 1

        # Compute effective spread interval
        effective_interval = max(
            1,
            int(
                self.config.fire_spread_speed
                / self.config.smoke_spread_rate_multiplier
            ),
        )

        # Evaluate smoke spread at the effective interval
        if self._step_counter % effective_interval == 0:
            self._propagate(fire_mask, heat_grid, obstacle_mask)

    def _propagate(
        self,
        fire_mask: np.ndarray,
        heat_grid: np.ndarray,
        obstacle_mask: np.ndarray,
    ) -> None:
        """Recompute smoke grids using BFS from all fire cells.

        For each fire cell, smoke spreads outward through walkable cells.
        Density starts at 1.0 at the fire source and decays by
        smoke_density_decay per Manhattan distance step. Temperature starts
        at heat_value * max_temperature_factor and decays by
        smoke_temperature_decay per distance step.

        Smoke does NOT spread through obstacle cells.
        """
        rows, cols = fire_mask.shape
        density = np.zeros((rows, cols), dtype=np.float32)
        temperature = np.zeros((rows, cols), dtype=np.float32)

        # --- Multi-source BFS for smoke distance computation ---
        # We use a single BFS pass starting from ALL fire cells simultaneously.
        # This computes the minimum Manhattan distance from any fire cell to
        # every reachable cell in O(rows*cols) time. Obstacles act as barriers
        # that smoke cannot pass through, creating realistic smoke corridors.
        distance = np.full((rows, cols), np.inf, dtype=np.float64)
        # Track maximum heat contribution at each cell (from nearest fire source)
        max_heat_at_cell = np.zeros((rows, cols), dtype=np.float32)

        # Initialize BFS queue with all fire cells at distance 0
        queue: deque[tuple[int, int]] = deque()
        fire_positions = np.argwhere(fire_mask)

        for pos in fire_positions:
            r, c = int(pos[0]), int(pos[1])
            distance[r, c] = 0
            max_heat_at_cell[r, c] = heat_grid[r, c]
            queue.append((r, c))

        # 4-connected directions
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # BFS traversal: each cell gets the distance from its nearest fire source.
        # Heat is propagated from the closest fire source to enable temperature
        # decay computation later.
        while queue:
            r, c = queue.popleft()
            current_dist = distance[r, c]

            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    # Cannot spread through obstacles (walls block smoke)
                    if obstacle_mask[nr, nc]:
                        continue
                    new_dist = current_dist + 1
                    if new_dist < distance[nr, nc]:
                        distance[nr, nc] = new_dist
                        # Track the heat from the closest fire source
                        max_heat_at_cell[nr, nc] = max_heat_at_cell[r, c]
                        queue.append((nr, nc))

        # --- Density decay model ---
        # Density = 1.0 at fire source, linearly decays by density_decay per
        # Manhattan distance step. This models smoke thinning as it travels
        # further from the fire. Cells beyond 1/density_decay distance have
        # zero density.
        reachable = np.isfinite(distance)
        density[reachable] = np.maximum(
            0.0,
            1.0 - self.config.smoke_density_decay * distance[reachable].astype(np.float32),
        )

        # --- Temperature decay model ---
        # Temperature at fire source = heat * (MAX_TEMP / fire_max_heat), scaling
        # the heat value into a meaningful Celsius range (up to 1000°C at max heat).
        # Temperature then decays linearly by smoke_temperature_decay per cell
        # distance, modeling heat dissipation through air.
        temp_at_source = max_heat_at_cell * (self._MAX_TEMPERATURE / max(self.config.fire_max_heat, 0.001))
        temperature[reachable] = np.maximum(
            0.0,
            temp_at_source[reachable]
            - self.config.smoke_temperature_decay * distance[reachable].astype(np.float32),
        )

        # Clamp density to [0, 1]
        density = np.clip(density, 0.0, 1.0)
        # Temperature stays >= 0 (already ensured by np.maximum above)

        # --- Danger score: weighted combination ---
        # Danger = 0.6 * density + 0.4 * normalized_temperature
        # This gives density more weight since smoke inhalation is the primary
        # cause of evacuation casualties, while temperature contributes to
        # structural and burn risk.
        normalized_temp = np.clip(temperature / self._MAX_TEMPERATURE, 0.0, 1.0)
        danger = (
            self._DENSITY_WEIGHT * density
            + self._TEMPERATURE_WEIGHT * normalized_temp
        )
        danger = np.clip(danger, 0.0, 1.0)

        self._density_grid = density
        self._temperature_grid = temperature
        self._danger_grid = danger

    def get_density_grid(self) -> np.ndarray:
        """Return smoke density per cell (0.0–1.0).

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with smoke density values.
            Non-smoke cells have density 0.0.
        """
        return self._density_grid.copy()

    def get_temperature_grid(self) -> np.ndarray:
        """Return temperature per cell (°C).

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with temperature values.
            Non-smoke cells have temperature 0.0.
        """
        return self._temperature_grid.copy()

    def get_danger_grid(self) -> np.ndarray:
        """Return composite smoke danger score per cell (0.0–1.0).

        The danger score is computed as:
            0.6 * density + 0.4 * normalized_temperature

        where normalized_temperature = temperature / MAX_TEMPERATURE, clamped to [0, 1].

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with danger scores.
        """
        return self._danger_grid.copy()
