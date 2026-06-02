from hexmcts.engine.dsu import DSU


def test_union_find_basic():
    d = DSU(5)
    assert not d.connected(0, 1)
    d.union(0, 1)
    d.union(1, 2)
    assert d.connected(0, 2)
    assert not d.connected(0, 3)


def test_rollback_restores_state():
    d = DSU(5)
    d.union(0, 1)
    log = d.new_frame()
    d.union(1, 2, log)      # recorded into frame
    d.union(2, 3, log)
    assert d.connected(0, 3)
    d.rollback(log)
    assert d.connected(0, 1)        # pre-frame union preserved
    assert not d.connected(0, 2)    # frame unions reverted


def test_copy_is_independent():
    d = DSU(5)
    d.union(0, 1)
    e = d.copy()
    e.union(1, 2)
    assert e.connected(0, 2)
    assert not d.connected(0, 2)


def test_rollback_restores_full_connectivity_under_random_unions():
    # Keystone property: after a frame of arbitrary unions, rollback must restore the
    # EXACT connectivity relation that held before the frame (every pair).
    import random

    rng = random.Random(0)
    n = 12
    d = DSU(n)
    for _ in range(5):  # pre-frame unions (must survive rollback)
        d.union(rng.randrange(n), rng.randrange(n))
    before = [[d.connected(i, j) for j in range(n)] for i in range(n)]
    log = d.new_frame()
    for _ in range(40):
        d.union(rng.randrange(n), rng.randrange(n), log)
    d.rollback(log)
    after = [[d.connected(i, j) for j in range(n)] for i in range(n)]
    assert before == after
