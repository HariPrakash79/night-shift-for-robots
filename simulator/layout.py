"""The fixed floor plan: two shelf blocks, two-wide aisles, docks and charger bays."""

from functools import cache

from simulator.interface import Cell, WarehouseMap

WIDTH = 32
HEIGHT = 24
SHELF_ROWS = (*range(3, 10), *range(12, 19))
SHELF_COLUMNS = tuple(x for x in range(2, 30) if x % 4 in (2, 3))
DOCKS: tuple[Cell, ...] = tuple((x, 0) for x in range(2, 30, 3))
CHARGER_BAYS: tuple[Cell, ...] = tuple((x, HEIGHT - 1) for x in range(6, 26))


@cache
def build_warehouse() -> WarehouseMap:
    """Build the warehouse; 20 charger bays, one per robot."""
    shelves = frozenset((x, y) for x in SHELF_COLUMNS for y in SHELF_ROWS)
    pick_faces = tuple(
        (x, y)
        for y in SHELF_ROWS
        for x in range(WIDTH)
        if (x, y) not in shelves and ((x - 1, y) in shelves or (x + 1, y) in shelves)
    )
    return WarehouseMap(WIDTH, HEIGHT, shelves, DOCKS, CHARGER_BAYS, pick_faces)
