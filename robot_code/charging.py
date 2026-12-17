"""When to go and charge, and when the battery is full enough to leave."""

from simulator.interface import Observation

CRITICAL_BATTERY = 15.0
IDLE_CHARGE_BELOW = 30.0
CHARGED_AT = 90.0


class ChargePolicy:
    """Charging state for one robot."""

    def __init__(self) -> None:
        self._battery = 100.0
        self.charging = False

    def update(self, observation: Observation) -> bool:
        """Return True while the robot should be charging."""
        if observation.battery_pct is not None:  # sensor dropouts keep the last value
            self._battery = observation.battery_pct
        limit = IDLE_CHARGE_BELOW if observation.task is None else CRITICAL_BATTERY
        if self._battery < limit:
            self.charging = True
        elif self._battery >= CHARGED_AT:
            self.charging = False
        return self.charging
