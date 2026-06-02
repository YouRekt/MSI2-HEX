from hexmcts.engine.geometry import (
    AXES,
    NEIGHBOR_OFFSETS,
    raw_neighbors,
    to_index,
    to_rc,
)


def test_index_roundtrip():
    n = 9
    for r in range(n):
        for c in range(n):
            assert to_rc(to_index(r, c, n), n) == (r, c)

def test_six_offsets_three_axes():
    assert len(NEIGHBOR_OFFSETS) == 6
    assert len(AXES) == 3
    # every axis is a pair of opposite offsets
    for a, b in AXES:
        assert (a[0] == -b[0]) and (a[1] == -b[1])
        assert a in NEIGHBOR_OFFSETS and b in NEIGHBOR_OFFSETS

def test_neighbor_symmetry():
    n = 9
    for cell in range(n * n):
        for nb in raw_neighbors(cell, n):
            assert cell in set(raw_neighbors(nb, n))

def test_corner_has_two_or_three_neighbors():
    n = 9
    # acute corner (0,0) has 2 neighbors on the standard Hex rhombus
    assert len(list(raw_neighbors(to_index(0, 0, n), n))) == 2
