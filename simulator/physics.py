"""Per-tick motor, heat and battery model."""

from dataclasses import dataclass

AMBIENT_C = 22.0
OVERHEAT_C = 85.0
COOLED_C = 65.0
IDLE_AMPS = 0.3
MOVING_AMPS = 2.0
LOAD_AMPS = 0.6
WORN_MOTOR_FACTOR = 2.1
WEAK_BATTERY_CAPACITY = 0.25
DRAIN_PCT_PER_AMP = 0.005  # a robot needs a few charges per shift
CHARGE_PCT_PER_TICK = 0.08
SERVICE_RESUME_PCT = 10.0
HEATING = 0.0434
COOLING = 0.01


@dataclass
class Hardware:
    """True physical state of one robot (never shown directly to robot_code)."""

    battery: float
    motor_factor: float = 1.0
    capacity: float = 1.0
    temp: float = AMBIENT_C
    current: float = IDLE_AMPS

    def tick(self, moving: bool, loaded: bool, charging: bool) -> None:
        """Advance one second."""
        current = IDLE_AMPS
        if moving:
            current = (MOVING_AMPS + (LOAD_AMPS if loaded else 0.0)) * self.motor_factor
        self.current = current
        self.temp += HEATING * current * current - COOLING * (self.temp - AMBIENT_C)
        if charging:
            self.battery = min(100.0, self.battery + CHARGE_PCT_PER_TICK)
        else:
            drain = current * DRAIN_PCT_PER_AMP / self.capacity
            self.battery = max(0.0, self.battery - drain)
