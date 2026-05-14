"""Minimal stub for the SensorSystem module.

This provides just enough interface to be referenced by the Floor dataclass
and BuildingManager. The full implementation is in Task 16.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from smart_evacuation.core.config import SimulationConfig


class SensorType(Enum):
    """Types of IoT sensors supported by the system."""

    SMOKE = "smoke"
    HEAT = "heat"
    MOTION = "motion"


@dataclass
class Sensor:
    """Represents a single IoT sensor placed on the grid.

    Attributes
    ----------
    sensor_type : SensorType
        The type of sensor.
    row : int
        Row position on the grid.
    col : int
        Column position on the grid.
    triggered : bool
        Whether the sensor is currently triggered.
    last_reading : float
        The last reading value from the sensor.
    """

    sensor_type: SensorType
    row: int
    col: int
    triggered: bool = False
    last_reading: float = 0.0


@dataclass
class SensorReadings:
    """Aggregated readings from all sensors.

    Attributes
    ----------
    triggered_smoke : list[tuple[int, int]]
        Positions of triggered smoke sensors.
    triggered_heat : list[tuple[int, int]]
        Positions of triggered heat sensors.
    motion_detected : list[tuple[int, int]]
        Positions of triggered motion sensors.
    active_count : int
        Total number of currently triggered sensors.
    """

    triggered_smoke: list[tuple[int, int]] = field(default_factory=list)
    triggered_heat: list[tuple[int, int]] = field(default_factory=list)
    motion_detected: list[tuple[int, int]] = field(default_factory=list)
    active_count: int = 0


class SensorSystem:
    """Simulated IoT sensor network feeding into the risk map.

    This is a minimal stub providing the interface needed by Floor and
    BuildingManager. Full implementation is in Task 16.

    Parameters
    ----------
    config : SimulationConfig
        Central configuration providing sensor parameters.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._sensors: list[Sensor] = []

    def add_sensor(self, sensor_type: SensorType, row: int, col: int) -> None:
        """Place a sensor at the given cell."""
        self._sensors.append(Sensor(sensor_type=sensor_type, row=row, col=col))

    def remove_sensor(self, row: int, col: int) -> None:
        """Remove sensor at the given cell."""
        self._sensors = [s for s in self._sensors if not (s.row == row and s.col == col)]

    def read_all(
        self,
        smoke_density: np.ndarray,
        temperature: np.ndarray,
        occupancy: np.ndarray,
    ) -> SensorReadings:
        """Poll all sensors and return aggregated readings.

        Parameters
        ----------
        smoke_density : np.ndarray
            Smoke density grid.
        temperature : np.ndarray
            Temperature grid.
        occupancy : np.ndarray
            Agent occupancy grid.

        Returns
        -------
        SensorReadings
            Aggregated sensor readings.
        """
        readings = SensorReadings()
        for sensor in self._sensors:
            r, c = sensor.row, sensor.col
            if sensor.sensor_type == SensorType.SMOKE:
                val = float(smoke_density[r, c])
                sensor.last_reading = val
                if val > self.config.sensor_smoke_threshold:
                    sensor.triggered = True
                    readings.triggered_smoke.append((r, c))
                else:
                    sensor.triggered = False
            elif sensor.sensor_type == SensorType.HEAT:
                val = float(temperature[r, c])
                sensor.last_reading = val
                if val > self.config.sensor_heat_threshold:
                    sensor.triggered = True
                    readings.triggered_heat.append((r, c))
                else:
                    sensor.triggered = False
            elif sensor.sensor_type == SensorType.MOTION:
                val = float(occupancy[r, c])
                sensor.last_reading = val
                if val > 0:
                    sensor.triggered = True
                    readings.motion_detected.append((r, c))
                else:
                    sensor.triggered = False

        readings.active_count = sum(1 for s in self._sensors if s.triggered)
        return readings

    def get_risk_boost_grid(self, rows: int, cols: int) -> np.ndarray:
        """Return additional risk values from triggered sensors.

        Applies risk boost within the configured influence radius (Manhattan distance).

        Parameters
        ----------
        rows : int
            Grid rows.
        cols : int
            Grid columns.

        Returns
        -------
        np.ndarray
            Float32 array of shape (rows, cols) with sensor risk boost values.
        """
        boost = np.zeros((rows, cols), dtype=np.float32)
        radius = self.config.sensor_influence_radius

        for sensor in self._sensors:
            if sensor.triggered:
                sr, sc = sensor.row, sensor.col
                for r in range(max(0, sr - radius), min(rows, sr + radius + 1)):
                    for c in range(max(0, sc - radius), min(cols, sc + radius + 1)):
                        dist = abs(r - sr) + abs(c - sc)
                        if dist <= radius:
                            # Boost decays with distance
                            boost[r, c] = max(
                                boost[r, c], 1.0 / (1.0 + dist)
                            )

        return boost

    def get_active_count(self) -> int:
        """Return number of currently triggered sensors."""
        return sum(1 for s in self._sensors if s.triggered)

    def get_sensor_positions(self) -> list[tuple[int, int, SensorType, bool]]:
        """Return (row, col, type, triggered) for all sensors."""
        return [(s.row, s.col, s.sensor_type, s.triggered) for s in self._sensors]
