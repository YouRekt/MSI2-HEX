import math

from hexmcts.engine import NEIGHBOR_OFFSETS, to_index, to_rc
from hexmcts.ui.layout import Layout


def _adjacent_pairs(n: int):
    for a in range(n * n):
        r, c = to_rc(a, n)
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                yield a, to_index(nr, nc, n)


def test_wall_segment_order_independent():
    lay = Layout(n=9)
    for a, b in _adjacent_pairs(9):
        seg_ab = lay.wall_segment(a, b)
        seg_ba = lay.wall_segment(b, a)
        # endpoints identical as an unordered pair
        assert set(_rounded(seg_ab)) == set(_rounded(seg_ba))


def test_wall_endpoints_on_bisector():
    lay = Layout(n=9)
    for a, b in _adjacent_pairs(9):
        ca = lay.cell_to_pixel(a)
        cb = lay.cell_to_pixel(b)
        mid = ((ca[0] + cb[0]) / 2, (ca[1] + cb[1]) / 2)
        (p1, p2) = lay.wall_segment(a, b)
        # midpoint of the segment equals the midpoint between centers
        seg_mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        assert math.isclose(seg_mid[0], mid[0], abs_tol=1e-6)
        assert math.isclose(seg_mid[1], mid[1], abs_tol=1e-6)
        # segment direction is perpendicular to the center-to-center direction
        d = (cb[0] - ca[0], cb[1] - ca[1])
        e = (p2[0] - p1[0], p2[1] - p1[1])
        dot = d[0] * e[0] + d[1] * e[1]
        assert math.isclose(dot, 0.0, abs_tol=1e-6)


def test_wall_endpoints_equidistant_from_centers():
    lay = Layout(n=9)
    for a, b in _adjacent_pairs(9):
        ca = lay.cell_to_pixel(a)
        cb = lay.cell_to_pixel(b)
        for p in lay.wall_segment(a, b):
            da = math.dist(p, ca)
            db = math.dist(p, cb)
            assert math.isclose(da, db, abs_tol=1e-6)


def _rounded(seg):
    return tuple((round(x, 6), round(y, 6)) for x, y in seg)
