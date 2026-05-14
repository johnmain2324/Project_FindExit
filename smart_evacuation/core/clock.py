"""Simulation clock managing time-step advancement and pause state."""


class SimulationClock:
    """Manages simulation time-step advancement and pause/resume state.

    The clock tracks the current simulation step and provides pause/resume
    control. When paused, tick() does not advance the step counter, allowing
    propagation modules to skip updates.

    Attributes
    ----------
    current_step : int
        The current simulation time step (read-only property).
    is_paused : bool
        Whether the simulation is currently paused (read-only property).
    """

    def __init__(self) -> None:
        self._current_step: int = 0
        self._paused: bool = False

    @property
    def current_step(self) -> int:
        """Return the current simulation time step."""
        return self._current_step

    @property
    def is_paused(self) -> bool:
        """Return True if the simulation is paused."""
        return self._paused

    def tick(self) -> bool:
        """Advance the simulation by one time step.

        Returns
        -------
        bool
            True if the step was advanced, False if the clock is paused.
        """
        if self._paused:
            return False
        self._current_step += 1
        return True

    def pause(self) -> None:
        """Pause the simulation. Subsequent tick() calls will not advance."""
        self._paused = True

    def resume(self) -> None:
        """Resume the simulation. Subsequent tick() calls will advance."""
        self._paused = False

    def reset(self) -> None:
        """Reset the clock to step 0 and unpause."""
        self._current_step = 0
        self._paused = False
