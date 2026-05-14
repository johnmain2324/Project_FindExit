"""Risk map computation module.

This package contains the risk map system that computes composite danger
scores combining fire, smoke, temperature, and movement cost data.
"""

from .risk_map import RiskMapSystem

__all__ = ["RiskMapSystem"]
