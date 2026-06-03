import pytest

from hexmcts.experiments.players_factory import PLAYER_KEYS, make_player


def test_player_keys_are_the_four_expected():
    assert set(PLAYER_KEYS) == {"uct", "rave", "uct_heur", "heuristic"}


def test_make_uct_player_has_choose_move_and_reset():
    p = make_player("uct", 500)
    assert hasattr(p, "choose_move")
    assert hasattr(p, "reset")
    assert isinstance(p.name, str)


def test_make_heuristic_ignores_sims_and_builds():
    p = make_player("heuristic", 0)
    assert hasattr(p, "choose_move")


def test_make_rave_and_uct_heur_build():
    assert make_player("rave", 500) is not None
    assert make_player("uct_heur", 500) is not None


def test_unknown_key_raises():
    with pytest.raises(ValueError):
        make_player("does_not_exist", 500)


def test_two_calls_return_independent_objects():
    a = make_player("uct", 500)
    b = make_player("uct", 500)
    assert a is not b
