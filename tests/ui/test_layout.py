import math

from hexmcts.engine import to_index, to_rc
from hexmcts.ui.layout import Layout


def test_roundtrip_every_cell():
    lay = Layout(n=9)
    for move in range(9 * 9):
        x, y = lay.cell_to_pixel(move)
        assert lay.pixel_to_cell((x, y)) == move


def test_centers_strictly_increase_along_axes():
    lay = Layout(n=9)
    # along a row (increasing q at fixed r), x strictly increases
    for r in range(9):
        xs = [lay.cell_to_pixel(to_index(r, c, 9))[0] for c in range(9)]
        assert all(b > a for a, b in zip(xs, xs[1:], strict=False))
    # down a column (increasing r at fixed q), y strictly increases
    for c in range(9):
        ys = [lay.cell_to_pixel(to_index(r, c, 9))[1] for r in range(9)]
        assert all(b > a for a, b in zip(ys, ys[1:], strict=False))


def test_pixel_formula_matches_spec():
    lay = Layout(n=9)
    s = lay.size
    ox, oy = lay.origin
    for move in range(9 * 9):
        r, c = to_rc(move, 9)
        ex = s * math.sqrt(3) * (c + r / 2) + ox
        ey = s * 1.5 * r + oy
        x, y = lay.cell_to_pixel(move)
        assert math.isclose(x, ex, abs_tol=1e-9)
        assert math.isclose(y, ey, abs_tol=1e-9)


def test_offboard_pixel_returns_none():
    lay = Layout(n=9)
    assert lay.pixel_to_cell((-500.0, -500.0)) is None
    assert lay.pixel_to_cell((100000.0, 100000.0)) is None


def test_near_center_clicks_hit_right_cell():
    lay = Layout(n=9)
    for move in range(9 * 9):
        x, y = lay.cell_to_pixel(move)
        # a small jitter well inside the hex maps back to the same cell
        assert lay.pixel_to_cell((x + 3.0, y - 3.0)) == move
