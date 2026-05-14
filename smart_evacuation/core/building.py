"""Multi-floor building support for the smart evacuation system.

Implements the Floor dataclass and BuildingManager class for managing
multiple floors with independent fire, smoke, and risk state. Supports
stairwell connections between adjacent floors and elevator cells that
are disabled during fire emergencies.

Cross-floor pathfinding includes floor transition costs via stairwells.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from smart_evacuation.core.config import SimulationConfig
from smart_evacuation.simulation.fire_propagation import FirePropagationModule
from smart_evacuation.simulation.smoke_propagation import SmokePropagationModule
from smart_evacuation.risk.risk_map import RiskMapSystem
from smart_evacuation.sensors.sensor_system import SensorSystem


@dataclass
class Floor:
    """Represents a single floor in the building.

    Each floor has independent fire, smoke, risk, and sensor state.
    Stairwell cells connect to adjacent floors for agent transitions.
    Elevator cells are disabled during fire emergencies.

    Attributes
    ----------
    level : int
        Floor level number (0-indexed).
    grid : np.ndarray
        Cell state grid of shape (rows, cols) with int8 values.
    fire_module : FirePropagationModule
        Independent fire propagation for this floor.
    smoke_module : SmokePropagationModule
        Independent smoke propagation for this floor.
    risk_map : RiskMapSystem
        Independent risk computation for this floor.
    sensor_system : SensorSystem
        Independent sensor network for this floor.
    stairwells : list[tuple[int, int]]
        Cell positions connecting to adjacent floors.
    elevators : list[tuple[int, int]]
        Elevator cell positions (disabled during emergency).
    """

    level: int
    grid: np.ndarray
    fire_module: FirePropagationModule
    smoke_module: SmokePropagationModule
    risk_map: RiskMapSystem
    sensor_system: SensorSystem
    stairwells: list[tuple[int, int]] = field(default_factory=list)
    elevators: list[tuple[int, int]] = field(default_factory=list)


class BuildingManager:
    """Manages multiple floors and cross-floor pathfinding.

    Each floor has independent simulation state. The BuildingManager
    coordinates floor switching, emergency state, and cross-floor
    pathfinding via stairwells.

    Parameters
    ----------
    config : SimulationConfig
        Central configuration for creating floor modules.
    """

    # Cost penalty for transitioning between floors via stairwell
    FLOOR_TRANSITION_COST: float = 10.0

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self._floors: dict[int, Floor] = {}
        self._active_floor: int = 0
        self._emergency_active: bool = False

    @property
    def emergency_active(self) -> bool:
        """Return whether a fire emergency is currently active."""
        return self._emergency_active

    @property
    def active_floor_level(self) -> int:
        """Return the currently active floor level."""
        return self._active_floor

    @property
    def floor_count(self) -> int:
        """Return the number of floors in the building."""
        return len(self._floors)

    def add_floor(
        self,
        level: int,
        grid: np.ndarray,
        stairwells: list[tuple[int, int]] | None = None,
        elevators: list[tuple[int, int]] | None = None,
    ) -> None:
        """Add a floor to the building.

        Creates independent fire, smoke, risk, and sensor modules for the floor.

        Parameters
        ----------
        level : int
            Floor level number.
        grid : np.ndarray
            Cell state grid of shape (rows, cols).
        stairwells : list[tuple[int, int]] | None
            Stairwell cell positions. Defaults to empty list.
        elevators : list[tuple[int, int]] | None
            Elevator cell positions. Defaults to empty list.
        """
        rows, cols = grid.shape

        fire_module = FirePropagationModule(self.config)
        fire_module.initialize(rows, cols, [])

        smoke_module = SmokePropagationModule(self.config)
        smoke_module.initialize(rows, cols)

        risk_map = RiskMapSystem(self.config)

        sensor_system = SensorSystem(self.config)

        floor = Floor(
            level=level,
            grid=grid.copy(),
            fire_module=fire_module,
            smoke_module=smoke_module,
            risk_map=risk_map,
            sensor_system=sensor_system,
            stairwells=list(stairwells) if stairwells else [],
            elevators=list(elevators) if elevators else [],
        )

        self._floors[level] = floor

        # Set active floor to first added floor if none set
        if len(self._floors) == 1:
            self._active_floor = level

    def get_floor(self, level: int) -> Floor:
        """Get a floor by level number.

        Parameters
        ----------
        level : int
            Floor level number.

        Returns
        -------
        Floor
            The floor at the specified level.

        Raises
        ------
        KeyError
            If the floor level does not exist.
        """
        if level not in self._floors:
            raise KeyError(f"Floor level {level} does not exist")
        return self._floors[level]

    def get_active_floor(self) -> Floor:
        """Get the currently active floor.

        Returns
        -------
        Floor
            The currently active floor.

        Raises
        ------
        KeyError
            If no floors have been added.
        """
        if not self._floors:
            raise KeyError("No floors in building")
        return self._floors[self._active_floor]

    def set_active_floor(self, level: int) -> None:
        """Set the active floor for rendering and editing.

        Parameters
        ----------
        level : int
            Floor level to activate.

        Raises
        ------
        KeyError
            If the floor level does not exist.
        """
        if level not in self._floors:
            raise KeyError(f"Floor level {level} does not exist")
        self._active_floor = level

    def set_emergency(self, active: bool) -> None:
        """Set or clear the fire emergency state.

        When emergency is active, elevator cells are not usable for
        floor transitions.

        Parameters
        ----------
        active : bool
            True to activate emergency, False to deactivate.
        """
        self._emergency_active = active

    def get_floor_levels(self) -> list[int]:
        """Return sorted list of all floor levels.

        Returns
        -------
        list[int]
            Sorted floor level numbers.
        """
        return sorted(self._floors.keys())

    def get_transition_cells(self, level: int) -> list[tuple[int, int]]:
        """Get cells available for floor transitions on a given floor.

        During emergency, only stairwells are available.
        When no emergency, both stairwells and elevators are available.

        Parameters
        ----------
        level : int
            Floor level to query.

        Returns
        -------
        list[tuple[int, int]]
            Available transition cells.

        Raises
        ------
        KeyError
            If the floor level does not exist.
        """
        floor = self.get_floor(level)
        cells = list(floor.stairwells)
        if not self._emergency_active:
            cells.extend(floor.elevators)
        return cells

    def find_cross_floor_path(
        self,
        start: tuple[int, int, int],
        end: tuple[int, int, int],
        pathfinder: object,
    ) -> list[tuple[int, int, int]]:
        """Find a path across multiple floors.

        Uses stairwells (and elevators if no emergency) to transition
        between floors. Each floor transition adds a cost penalty.

        The algorithm:
        1. If start and end are on the same floor, find path on that floor.
        2. Otherwise, find path from start to nearest stairwell on start floor,
           transition to adjacent floor, repeat until reaching end floor,
           then find path from stairwell to end on the end floor.

        Parameters
        ----------
        start : tuple[int, int, int]
            Starting position (row, col, floor_level).
        end : tuple[int, int, int]
            Ending position (row, col, floor_level).
        pathfinder : object
            A Pathfinder instance (typed as object to avoid circular imports).

        Returns
        -------
        list[tuple[int, int, int]]
            Path as list of (row, col, floor_level) tuples.
            Empty list if no path exists.
        """
        start_row, start_col, start_floor = start
        end_row, end_col, end_floor = end

        # Validate floors exist
        if start_floor not in self._floors or end_floor not in self._floors:
            return []

        # Same floor — delegate to single-floor pathfinding
        if start_floor == end_floor:
            floor = self._floors[start_floor]
            risk_grid = floor.risk_map.get_risk_grid()
            # Use pathfinder's find_path method
            result = pathfinder.find_path(  # type: ignore[attr-defined]
                (start_row, start_col),
                (end_row, end_col),
                risk_grid,
            )
            if result.path:
                return [(r, c, start_floor) for r, c in result.path]
            return []

        # Multi-floor path: build path floor by floor
        path: list[tuple[int, int, int]] = []
        current_pos = (start_row, start_col)
        current_floor = start_floor

        # Determine direction of floor traversal
        direction = 1 if end_floor > start_floor else -1
        floors_to_traverse = list(range(start_floor, end_floor, direction))

        for floor_level in floors_to_traverse:
            floor = self._floors[floor_level]
            transition_cells = self.get_transition_cells(floor_level)

            if not transition_cells:
                return []  # No way to transition

            # Find path from current position to nearest transition cell
            risk_grid = floor.risk_map.get_risk_grid()
            best_path: list[tuple[int, int]] = []
            best_cost = float("inf")

            for tc in transition_cells:
                result = pathfinder.find_path(  # type: ignore[attr-defined]
                    current_pos, tc, risk_grid
                )
                if result.path and result.total_cost < best_cost:
                    best_path = result.path
                    best_cost = result.total_cost

            if not best_path:
                return []  # No path to any transition cell

            # Add path on this floor (excluding last cell which is the transition)
            for r, c in best_path[:-1]:
                path.append((r, c, floor_level))

            # Transition to next floor
            transition_cell = best_path[-1]
            path.append((transition_cell[0], transition_cell[1], floor_level))

            # Move to next floor at same position
            next_floor = floor_level + direction
            current_pos = transition_cell
            current_floor = next_floor

        # Final floor: path from transition cell to end
        floor = self._floors[end_floor]
        risk_grid = floor.risk_map.get_risk_grid()
        result = pathfinder.find_path(  # type: ignore[attr-defined]
            current_pos, (end_row, end_col), risk_grid
        )
        if result.path:
            for r, c in result.path:
                path.append((r, c, end_floor))
        else:
            return []

        return path
