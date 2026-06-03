from hexmcts.players import (
    SQRT2,
    HeuristicPlayer,
    Player,
    PlayoutPolicy,
    RandomPlayer,
    RandomPlayout,
    UCTPlayer,
)


def test_public_player_exports_exist():
    assert Player is not None and PlayoutPolicy is not None
    assert RandomPlayer().name == "random"
    assert RandomPlayout() is not None
    assert HeuristicPlayer().name == "heuristic"
    assert UCTPlayer(simulations=5).name == "uct-5"
    assert isinstance(SQRT2, float)
