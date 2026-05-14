"""Simulation modules for fire and smoke propagation.

This package contains the propagation engines that drive the dynamic
hazard simulation in the smart evacuation system.
"""

from .fire_propagation import FirePropagationModule
from .smoke_propagation import SmokePropagationModule

__all__ = ["FirePropagationModule", "SmokePropagationModule"]
