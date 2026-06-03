"""Pointy-top axial->pixel layout for the n x n Hex rhombus.

Pure geometry/pixel math only. Hex grid constants (n, neighbor axes) come from
the engine; this module adds only pixel constants. The two public functions
cell_to_pixel / pixel_to_cell are the unit-test surface.
"""
from __future__ import annotations

import math

from hexmcts.engine import Move, to_rc

from . import theme

SQRT3 = math.sqrt(3.0)


class Layout:
    """Maps engine Move <-> screen pixel for a pointy-top rhombus board.

    The board's pixel bounding box is computed from the cell centers, then
    centered horizontally in the window with a top margin; ``origin`` is the
    pixel offset added to the bare axial formula so the whole board fits.
    """

    def __init__(self, n: int, size: float = theme.HEX_SIZE) -> None:
        self.n = n
        self.size = size
        self.origin = self._compute_origin()

    def _bare(self, r: int, c: int) -> tuple[float, float]:
        x = self.size * SQRT3 * (c + r / 2.0)
        y = self.size * 1.5 * r
        return x, y

    def _compute_origin(self) -> tuple[float, float]:
        n = self.n
        xs: list[float] = []
        ys: list[float] = []
        for r in range(n):
            for c in range(n):
                x, y = self._bare(r, c)
                xs.append(x)
                ys.append(y)
        min_x, max_x = min(xs), max(xs)
        min_y = min(ys)
        # half a hex of padding so border hexes are not clipped
        pad_x = self.size * SQRT3
        pad_y = self.size * 1.5
        board_w = (max_x - min_x) + 2 * pad_x
        ox = (theme.WINDOW_W - board_w) / 2.0 - min_x + pad_x
        oy = theme.BOARD_MARGIN - min_y + pad_y
        return ox, oy

    def cell_to_pixel(self, move: Move) -> tuple[float, float]:
        r, c = to_rc(move, self.n)
        bx, by = self._bare(r, c)
        ox, oy = self.origin
        return bx + ox, by + oy

    def pixel_to_cell(self, pos: tuple[float, float]) -> Move | None:
        """Nearest-center hit test; None if outside every hex (off-board)."""
        px, py = pos
        best_move: Move | None = None
        best_d2 = math.inf
        for move in range(self.n * self.n):
            cx, cy = self.cell_to_pixel(move)
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_move = move
        # accept only if within the hex's incircle-ish radius (circumradius = size)
        if best_d2 <= self.size * self.size:
            return best_move
        return None

    def wall_segment(
        self, a: Move, b: Move
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Endpoints of the wall drawn on the shared edge between cells a and b.

        Order-independent: wall_segment(a, b) and wall_segment(b, a) return the
        same unordered endpoint pair. The segment is the perpendicular bisector
        of the two centers, centered on their midpoint, with length = the hex
        edge length (circumradius = size  ->  edge length = size).
        """
        # Use an order-independent reference for the direction so (a,b)==(b,a).
        lo, hi = (a, b) if a <= b else (b, a)
        cl = self.cell_to_pixel(lo)
        ch = self.cell_to_pixel(hi)
        mx, my = (cl[0] + ch[0]) / 2.0, (cl[1] + ch[1]) / 2.0
        dx, dy = ch[0] - cl[0], ch[1] - cl[1]
        dist = math.hypot(dx, dy)
        # unit perpendicular to the center-to-center direction
        ux, uy = -dy / dist, dx / dist
        half = self.size / 2.0  # half the hex edge length (edge length == circumradius)
        p1 = (mx + ux * half, my + uy * half)
        p2 = (mx - ux * half, my - uy * half)
        return p1, p2
