"""Shared types and enumerations for the smart evacuation system."""

from enum import IntEnum
from dataclasses import dataclass


class CellState(IntEnum):
    """Represents the state of a single cell in the simulation grid.

    Values correspond to the cell_state numpy array (int8, shape (rows, cols)).
    SENSOR cells are visual markers only and remain walkable.
    """

    WALKABLE = 0
    OBSTACLE = 1
    EXIT = 2
    FIRE = 3
    STAIRWELL = 4
    ELEVATOR = 5
    SENSOR = 6


@dataclass
class Position:
    """A 2D grid position."""

    row: int
    col: int

    def as_tuple(self) -> tuple[int, int]:
        """Return position as (row, col) tuple."""
        return (self.row, self.col)
