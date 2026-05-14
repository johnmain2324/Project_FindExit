"""Risk map computation for the smart evacuation system.

Computes composite risk scores per cell combining fire proximity, smoke density,
temperature, and movement cost. An optional sensor boost grid adds additional
risk from triggered IoT sensors.

The risk score formula:
    risk_score(cell) = clamp(0, 1,
        w_fire * fire_proximity_risk(cell) +
        w_smoke * smoke_density(cell) +
        w_temp * normalize_temperature(cell) +
        w_movement * movement_cost(cell) +
        sensor_boost(cell)
    )

Where:
    - fire_proximity_risk: 1.0 if on fire, decays as 1/(1+distance) from nearest fire
    - smoke_density: direct smoke density value (0.0–1.0)
    - normalize_temperature: (temp - 20) / (max_temp - 20), clamped to [0, 1]
    - movement_cost: occupancy-based congestion penalty normalized to [0, 1]
    - sensor_boost: additional risk from triggered sensors

Danger level classification based on maximum risk score:
    - Safe: max risk < 0.25
    - Caution: max risk < 0.5
    - Danger: max risk < 0.75
    - Critical: max risk >= 0.75
"""

from collections import deque

import numpy as np

from smart_evacuation.core.config import SimulationConfig


class RiskMapSystem:
    """Computes composite risk scores combining fire, smoke, temperature, and movement cost.

    Uses numpy vectorized operations for performance. The update() method
    recomputes all risk scores from the current simulation state within a
    single frame update.

    Parameters
    ----------
    config : SimulationConfig
        Central configuration providing risk weight parameters:
        risk_fire_weight, risk_smoke_weight, risk_temperature_weight,
        risk_movement_weight.
    """

    # Maximum temperature for normalization (°C). Ambient is 20°C.
    _MAX_TEMPERATURE: float = 1000.0
    _AMBIENT_TEMPERATURE: float = 20.0

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._risk_grid: np.ndarray = np.zeros(
            (config.rows, config.cols), dtype=np.float32
        )

    def update(  # pylint: disable=too-many-arguments
        self,
        fire_mask: np.ndarray,
        heat_grid: np.ndarray,
        smoke_density: np.ndarray,
        temperature_grid: np.ndarray,
        sensor_boost: np.ndarray | None = None,
    ) -> None:
        """Recompute all risk scores from current simulation state.

        Parameters
        ----------
        fire_mask : np.ndarray
            Boolean array of shape (rows, cols) where True indicates fire.
        heat_grid : np.ndarray
            Float32 array of shape (rows, cols) with heat values per cell.
            Accepted for interface consistency with the simulation loop;
            fire_mask drives fire_proximity_risk computation.
        smoke_density : np.ndarray
            Float32 array of shape (rows, cols) with smoke density (0.0–1.0).
        temperature_grid : np.ndarray
            Float32 array of shape (rows, cols) with temperature values (°C).
        sensor_boost : np.ndarray | None
            Optional float32 array of shape (rows, cols) with additional risk
            from triggered sensors. If None, no sensor boost is applied.
        """
        _ = heat_grid  # Reserved for future use; fire_mask drives proximity risk
        rows, cols = fire_mask.shape

        # Ensure internal grid matches input dimensions
        if self._risk_grid.shape != (rows, cols):
            self._risk_grid = np.zeros((rows, cols), dtype=np.float32)

        # 1. Fire proximity risk: 1.0 on fire, decays with distance
        fire_proximity = self._compute_fire_proximity(fire_mask)

        # 2. Smoke density (already 0.0–1.0)
        smoke_component = np.clip(smoke_density.astype(np.float32), 0.0, 1.0)

        # 3. Normalized temperature: (temp - 20) / (max_temp - 20), clamped [0, 1]
        temp_range = self._MAX_TEMPERATURE - self._AMBIENT_TEMPERATURE
        normalized_temp = np.clip(
            (temperature_grid.astype(np.float32) - self._AMBIENT_TEMPERATURE) / temp_range,
            0.0,
            1.0,
        )

        # 4. Movement cost (placeholder — zeros until agents are implemented)
        movement_cost = np.zeros((rows, cols), dtype=np.float32)

        # 5. Sensor boost
        boost = (
            np.clip(sensor_boost.astype(np.float32), 0.0, 1.0)
            if sensor_boost is not None
            else np.zeros((rows, cols), dtype=np.float32)
        )

        # Weighted sum
        risk = (
            self.config.risk_fire_weight * fire_proximity
            + self.config.risk_smoke_weight * smoke_component
            + self.config.risk_temperature_weight * normalized_temp
            + self.config.risk_movement_weight * movement_cost
            + boost
        )

        # Clamp to [0.0, 1.0]
        self._risk_grid = np.clip(risk, 0.0, 1.0)

    def get_risk_grid(self) -> np.ndarray:
        """Return normalized risk scores (0.0–1.0) per cell.

        Returns a copy to prevent external mutation.

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with risk scores.
        """
        return self._risk_grid.copy()

    def get_risk_at(self, row: int, col: int) -> float:
        """Return risk score for a specific cell.

        Parameters
        ----------
        row : int
            Row index of the cell.
        col : int
            Column index of the cell.

        Returns
        -------
        float
            Risk score in [0.0, 1.0] for the specified cell.

        Raises
        ------
        IndexError
            If row or col is out of bounds.
        """
        return float(self._risk_grid[row, col])

    def get_danger_level(self) -> str:
        """Return overall danger classification based on maximum risk score.

        Classification thresholds:
            - Safe: max risk < 0.25
            - Caution: max risk < 0.5
            - Danger: max risk < 0.75
            - Critical: max risk >= 0.75

        Returns
        -------
        str
            One of "Safe", "Caution", "Danger", or "Critical".
        """
        max_risk = float(np.max(self._risk_grid))

        if max_risk < 0.25:
            return "Safe"
        if max_risk < 0.5:
            return "Caution"
        if max_risk < 0.75:
            return "Danger"
        return "Critical"

    def _compute_fire_proximity(  # pylint: disable=too-many-locals
        self, fire_mask: np.ndarray
    ) -> np.ndarray:
        """Compute fire proximity risk for all cells.

        Cells on fire have risk 1.0. Other cells decay as 1/(1+distance)
        where distance is the Manhattan distance to the nearest fire cell,
        computed via multi-source BFS.

        Parameters
        ----------
        fire_mask : np.ndarray
            Boolean array where True indicates a fire cell.

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with fire proximity risk
            values in [0.0, 1.0].
        """
        rows, cols = fire_mask.shape
        proximity = np.zeros((rows, cols), dtype=np.float32)

        # If no fire, return zeros
        if not np.any(fire_mask):
            return proximity

        # --- Multi-source BFS for minimum distance to nearest fire ---
        # This is the same technique used in Voronoi diagram computation:
        # start BFS from all fire cells simultaneously. Each cell gets the
        # distance to its nearest fire source in O(rows*cols) time.
        distance = np.full((rows, cols), -1, dtype=np.int32)
        queue: deque[tuple[int, int]] = deque()

        # Initialize with all fire cells at distance 0
        fire_positions = np.argwhere(fire_mask)
        for pos in fire_positions:
            r, c = int(pos[0]), int(pos[1])
            distance[r, c] = 0
            queue.append((r, c))

        # 4-connected BFS (no obstacle blocking — fire proximity is "as the
        # crow flies" through walls, representing radiant heat danger)
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        while queue:
            r, c = queue.popleft()
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and distance[nr, nc] == -1:
                    distance[nr, nc] = distance[r, c] + 1
                    queue.append((nr, nc))

        # --- Inverse-distance decay: 1/(1+d) ---
        # This gives fire cells risk=1.0, adjacent cells risk=0.5, two cells
        # away risk=0.33, etc. The decay is hyperbolic rather than linear,
        # ensuring fire proximity always contributes some risk even at distance.
        reachable = distance >= 0
        proximity[reachable] = 1.0 / (1.0 + distance[reachable].astype(np.float32))

        return proximity
