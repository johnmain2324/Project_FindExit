"""Vision package: blueprint scanning and image processing for the Smart Evacuation System.

Public API:
    BlueprintScanner — Floor plan image to grid conversion (PNG, JPG, PDF).
"""

from .blueprint_scanner import BlueprintScanner

__all__ = [
    "BlueprintScanner",
]
