"""The fixed floor plan: two shelf blocks, two-wide aisles, docks and charger bays."""

from functools import cache

from simulator.interface import Cell, WarehouseMap

WIDTH = 32
HEIGHT = 24
SHELF_ROWS = (*range(3, 10), *range(12, 19))
SHELF_COLUMNS = tuple(x for x in range(2, 30) if x % 4 in (2, 3))
DOCKS: tuple[Cell, ...] = tuple((x, 0) for x in range(2, 30, 3))


@cache
def build_warehouse(robot_count: int = 100) -> WarehouseMap:
    """Build the warehouse and private charger bays for one fleet."""
    shelves = frozenset((x, y) for x in SHELF_COLUMNS for y in SHELF_ROWS)
    pick_faces = tuple(
        (x, y)
        for y in SHELF_ROWS
        for x in range(WIDTH)
        if (x, y) not in shelves and ((x - 1, y) in shelves or (x + 1, y) in shelves)
    )
    charger_bays = tuple((x, y) for y in range(HEIGHT - 5, HEIGHT) for x in range(WIDTH))[
        :robot_count
    ]
    return WarehouseMap(WIDTH, HEIGHT, shelves, DOCKS, charger_bays, pick_faces)
