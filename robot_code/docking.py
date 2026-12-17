"""Final approach onto the charger contacts."""

BASE_DOCK_SPEED = 0.2
REFERENCE_MASS_KG = 30.0


def dock_speed(mass_kg: float) -> float:
    """Heavier robots need more speed to seat on the contacts."""
    return BASE_DOCK_SPEED * mass_kg / REFERENCE_MASS_KG
