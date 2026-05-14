"""Sensors module — IoT sensor simulation for the smart evacuation system.

Public API:
    SensorSystem — Simulated IoT sensor network feeding into the risk map.
    SensorType   — Enum of sensor types (SMOKE, HEAT, MOTION).
    Sensor       — Dataclass representing a single sensor.
"""

from .sensor_system import SensorSystem, SensorType, Sensor

__all__ = [
    "SensorSystem",
    "SensorType",
    "Sensor",
]
