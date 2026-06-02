from hexmcts.engine.walls import Walls, edge_key


def test_edge_key_is_unordered():
    assert edge_key(3, 7) == edge_key(7, 3) == (3, 7)

def test_blocks_is_symmetric():
    w = Walls(frozenset({edge_key(0, 1)}))
    assert w.blocks(0, 1) and w.blocks(1, 0)
    assert not w.blocks(0, 9)

def test_count():
    w = Walls(frozenset({edge_key(0, 1), edge_key(5, 6)}))
    assert len(w) == 2
