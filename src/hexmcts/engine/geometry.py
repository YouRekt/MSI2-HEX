"""Hex geometry for the n x n rhombus board (axial coords: q=col, r=row).

The six neighbours of a cell come in three opposite-direction axis-pairs;
the three pairs are exactly the three wall orientations.
"""
from collections.abc import Iterator

# (dr, dc) for the 6 axial neighbours on a Hex rhombus.
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0),      # axis 0
    (0, -1), (0, 1),      # axis 1
    (-1, 1), (1, -1),     # axis 2
)

# Three axes, each a pair of opposite offsets.
AXES: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((-1, 0), (1, 0)),
    ((0, -1), (0, 1)),
    ((-1, 1), (1, -1)),
)


def to_index(r: int, c: int, n: int) -> int:
    return r * n + c


def to_rc(idx: int, n: int) -> tuple[int, int]:
    return divmod(idx, n)


def in_bounds(r: int, c: int, n: int) -> bool:
    return 0 <= r < n and 0 <= c < n


def raw_neighbors(idx: int, n: int) -> Iterator[int]:
    """Neighbours ignoring walls and occupancy (geometry only)."""
    r, c = to_rc(idx, n)
    for dr, dc in NEIGHBOR_OFFSETS:
        nr, nc = r + dr, c + dc
        if in_bounds(nr, nc, n):
            yield to_index(nr, nc, n)
