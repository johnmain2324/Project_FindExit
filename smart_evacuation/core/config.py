"""Central configuration module with all tunable simulation parameters.

All parameters have documented defaults and valid ranges. The validate() method
checks values at startup and returns warnings for out-of-range parameters.
"""

from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Central configuration — all tunable parameters with defaults.

    Parameters
    ----------
    rows : int
        Grid height in cells. Valid range: 5–200. Default: 25.
    cols : int
        Grid width in cells. Valid range: 5–200. Default: 40.
    fire_spread_speed : int
        Time steps between fire propagation evaluations. Valid range: 1–20. Default: 3.
    fire_burn_probability : float
        Ignition probability per adjacent walkable cell. Valid range: 0.0–1.0. Default: 0.3.
    fire_max_heat : float
        Maximum heat value a fire cell can reach. Valid range: 0.1–10.0. Default: 1.0.
    fire_heat_increment : float
        Heat increase per simulation step. Valid range: 0.01–1.0. Default: 0.1.
    smoke_spread_rate_multiplier : float
        Smoke spread rate relative to fire speed. Valid range: 1.0–10.0. Default: 2.0.
    smoke_density_decay : float
        Smoke density reduction per cell distance from source. Valid range: 0.01–1.0. Default: 0.15.
    smoke_temperature_decay : float
        Temperature reduction (°C) per cell distance from source. Valid range: 0.1–50.0. Default: 5.0.
    risk_fire_weight : float
        Weight for fire proximity in risk calculation. Valid range: 0.0–1.0. Default: 0.4.
    risk_smoke_weight : float
        Weight for smoke density in risk calculation. Valid range: 0.0–1.0. Default: 0.3.
    risk_temperature_weight : float
        Weight for temperature in risk calculation. Valid range: 0.0–1.0. Default: 0.2.
    risk_movement_weight : float
        Weight for movement cost in risk calculation. Valid range: 0.0–1.0. Default: 0.1.
    path_distance_weight : float
        Weight for distance in path cost function. Valid range: 0.0–10.0. Default: 1.0.
    path_risk_weight : float
        Weight for risk in path cost function. Valid range: 0.0–20.0. Default: 5.0.
    path_smoke_weight : float
        Weight for smoke in path cost function. Valid range: 0.0–20.0. Default: 3.0.
    path_danger_threshold : float
        Risk score that triggers rerouting. Valid range: 0.0–1.0. Default: 0.7.
    path_cache_enabled : bool
        Whether to cache computed paths. Default: True.
    agent_max_count : int
        Maximum number of agents per floor. Valid range: 1–1000. Default: 200.
    agent_default_speed : float
        Default agent movement speed (cells per time step). Valid range: 0.1–5.0. Default: 1.0.
    agent_congestion_capacity : int
        Max agents per cell before congestion penalty. Valid range: 1–20. Default: 3.
    agent_congestion_penalty : float
        Speed penalty multiplier for congested cells. Valid range: 0.0–10.0. Default: 2.0.
    sensor_smoke_threshold : float
        Smoke density that triggers a smoke sensor. Valid range: 0.0–1.0. Default: 0.3.
    sensor_heat_threshold : float
        Temperature (°C) that triggers a heat sensor. Valid range: 30.0–500.0. Default: 60.0.
    sensor_influence_radius : int
        Manhattan distance for sensor risk boost. Valid range: 1–10. Default: 3.
    target_fps : int
        Target rendering frame rate. Valid range: 10–120. Default: 60.
    simulation_fps : int
        Simulation steps per second. Valid range: 1–60. Default: 10.
    max_path_calc_ms : float
        Maximum milliseconds for a single path calculation. Valid range: 1.0–500.0. Default: 50.0.
    """

    # Grid
    rows: int = 25
    cols: int = 40

    # Fire propagation
    fire_spread_speed: int = 3
    fire_burn_probability: float = 0.3
    fire_max_heat: float = 1.0
    fire_heat_increment: float = 0.1

    # Smoke propagation
    smoke_spread_rate_multiplier: float = 2.0
    smoke_density_decay: float = 0.15
    smoke_temperature_decay: float = 5.0

    # Risk map weights
    risk_fire_weight: float = 0.4
    risk_smoke_weight: float = 0.3
    risk_temperature_weight: float = 0.2
    risk_movement_weight: float = 0.1

    # Pathfinding
    path_distance_weight: float = 1.0
    path_risk_weight: float = 5.0
    path_smoke_weight: float = 3.0
    path_danger_threshold: float = 0.7
    path_cache_enabled: bool = True

    # Agents
    agent_max_count: int = 200
    agent_default_speed: float = 1.0
    agent_congestion_capacity: int = 3
    agent_congestion_penalty: float = 2.0

    # Sensors
    sensor_smoke_threshold: float = 0.3
    sensor_heat_threshold: float = 60.0
    sensor_influence_radius: int = 3

    # Performance
    target_fps: int = 60
    simulation_fps: int = 10
    max_path_calc_ms: float = 50.0

    def validate(self) -> list[str]:
        """Return list of validation warnings for out-of-range values.

        Checks each parameter against its documented valid range. Returns a
        warning string for each parameter that falls outside bounds. Does not
        modify the configuration — callers can choose to apply defaults or
        reject the configuration.
        """
        warnings: list[str] = []

        # Grid dimensions
        if not (5 <= self.rows <= 200):
            warnings.append(
                f"rows={self.rows} is outside valid range [5, 200]; default is 25"
            )
        if not (5 <= self.cols <= 200):
            warnings.append(
                f"cols={self.cols} is outside valid range [5, 200]; default is 40"
            )

        # Fire propagation
        if not (1 <= self.fire_spread_speed <= 20):
            warnings.append(
                f"fire_spread_speed={self.fire_spread_speed} is outside valid range [1, 20]; default is 3"
            )
        if not (0.0 <= self.fire_burn_probability <= 1.0):
            warnings.append(
                f"fire_burn_probability={self.fire_burn_probability} is outside valid range [0.0, 1.0]; default is 0.3"
            )
        if not (0.1 <= self.fire_max_heat <= 10.0):
            warnings.append(
                f"fire_max_heat={self.fire_max_heat} is outside valid range [0.1, 10.0]; default is 1.0"
            )
        if not (0.01 <= self.fire_heat_increment <= 1.0):
            warnings.append(
                f"fire_heat_increment={self.fire_heat_increment} is outside valid range [0.01, 1.0]; default is 0.1"
            )

        # Smoke propagation
        if not (1.0 <= self.smoke_spread_rate_multiplier <= 10.0):
            warnings.append(
                f"smoke_spread_rate_multiplier={self.smoke_spread_rate_multiplier} is outside valid range [1.0, 10.0]; default is 2.0"
            )
        if not (0.01 <= self.smoke_density_decay <= 1.0):
            warnings.append(
                f"smoke_density_decay={self.smoke_density_decay} is outside valid range [0.01, 1.0]; default is 0.15"
            )
        if not (0.1 <= self.smoke_temperature_decay <= 50.0):
            warnings.append(
                f"smoke_temperature_decay={self.smoke_temperature_decay} is outside valid range [0.1, 50.0]; default is 5.0"
            )

        # Risk map weights
        if not (0.0 <= self.risk_fire_weight <= 1.0):
            warnings.append(
                f"risk_fire_weight={self.risk_fire_weight} is outside valid range [0.0, 1.0]; default is 0.4"
            )
        if not (0.0 <= self.risk_smoke_weight <= 1.0):
            warnings.append(
                f"risk_smoke_weight={self.risk_smoke_weight} is outside valid range [0.0, 1.0]; default is 0.3"
            )
        if not (0.0 <= self.risk_temperature_weight <= 1.0):
            warnings.append(
                f"risk_temperature_weight={self.risk_temperature_weight} is outside valid range [0.0, 1.0]; default is 0.2"
            )
        if not (0.0 <= self.risk_movement_weight <= 1.0):
            warnings.append(
                f"risk_movement_weight={self.risk_movement_weight} is outside valid range [0.0, 1.0]; default is 0.1"
            )

        # Pathfinding
        if not (0.0 <= self.path_distance_weight <= 10.0):
            warnings.append(
                f"path_distance_weight={self.path_distance_weight} is outside valid range [0.0, 10.0]; default is 1.0"
            )
        if not (0.0 <= self.path_risk_weight <= 20.0):
            warnings.append(
                f"path_risk_weight={self.path_risk_weight} is outside valid range [0.0, 20.0]; default is 5.0"
            )
        if not (0.0 <= self.path_smoke_weight <= 20.0):
            warnings.append(
                f"path_smoke_weight={self.path_smoke_weight} is outside valid range [0.0, 20.0]; default is 3.0"
            )
        if not (0.0 <= self.path_danger_threshold <= 1.0):
            warnings.append(
                f"path_danger_threshold={self.path_danger_threshold} is outside valid range [0.0, 1.0]; default is 0.7"
            )

        # Agents
        if not (1 <= self.agent_max_count <= 1000):
            warnings.append(
                f"agent_max_count={self.agent_max_count} is outside valid range [1, 1000]; default is 200"
            )
        if not (0.1 <= self.agent_default_speed <= 5.0):
            warnings.append(
                f"agent_default_speed={self.agent_default_speed} is outside valid range [0.1, 5.0]; default is 1.0"
            )
        if not (1 <= self.agent_congestion_capacity <= 20):
            warnings.append(
                f"agent_congestion_capacity={self.agent_congestion_capacity} is outside valid range [1, 20]; default is 3"
            )
        if not (0.0 <= self.agent_congestion_penalty <= 10.0):
            warnings.append(
                f"agent_congestion_penalty={self.agent_congestion_penalty} is outside valid range [0.0, 10.0]; default is 2.0"
            )

        # Sensors
        if not (0.0 <= self.sensor_smoke_threshold <= 1.0):
            warnings.append(
                f"sensor_smoke_threshold={self.sensor_smoke_threshold} is outside valid range [0.0, 1.0]; default is 0.3"
            )
        if not (30.0 <= self.sensor_heat_threshold <= 500.0):
            warnings.append(
                f"sensor_heat_threshold={self.sensor_heat_threshold} is outside valid range [30.0, 500.0]; default is 60.0"
            )
        if not (1 <= self.sensor_influence_radius <= 10):
            warnings.append(
                f"sensor_influence_radius={self.sensor_influence_radius} is outside valid range [1, 10]; default is 3"
            )

        # Performance
        if not (10 <= self.target_fps <= 120):
            warnings.append(
                f"target_fps={self.target_fps} is outside valid range [10, 120]; default is 60"
            )
        if not (1 <= self.simulation_fps <= 60):
            warnings.append(
                f"simulation_fps={self.simulation_fps} is outside valid range [1, 60]; default is 10"
            )
        if not (1.0 <= self.max_path_calc_ms <= 500.0):
            warnings.append(
                f"max_path_calc_ms={self.max_path_calc_ms} is outside valid range [1.0, 500.0]; default is 50.0"
            )

        return warnings
