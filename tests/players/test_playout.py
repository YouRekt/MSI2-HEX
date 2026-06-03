import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.playout import PlayoutPolicy, RandomPlayout


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_randomplayout_is_a_policy():
    pol: PlayoutPolicy = RandomPlayout()
    assert isinstance(pol, PlayoutPolicy)


def test_rollout_returns_valid_winner():
    # 0 walls => no draws; winner must be 1 or 2 (R8: draws only possible with walls).
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    w = RandomPlayout().rollout(s, _rng(5))
    assert w in (1, 2)


def test_rollout_returns_none_for_drawn_terminal():
    import types
    drawn = types.SimpleNamespace(
        is_terminal=lambda: True,
        winner=lambda: None,
        clone=lambda: drawn,
    )
    result = RandomPlayout().rollout(drawn, _rng(0))  # type: ignore[arg-type]
    assert result is None


def test_rollout_does_not_mutate_input_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    before = s.board.copy()
    before_player = s.current_player
    RandomPlayout().rollout(s, _rng(5))
    assert np.array_equal(s.board, before)
    assert s.current_player == before_player


def test_rollout_deterministic_under_fixed_rng():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    assert RandomPlayout().rollout(s, _rng(11)) == RandomPlayout().rollout(s, _rng(11))


def test_rollout_from_terminal_returns_existing_winner():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    n = s.n
    for r in range(n):
        s.make(r * n + 0)
        if r < n - 1:
            s.make(r * n + (n - 1))
    assert s.is_terminal() and s.winner() == 1
    assert RandomPlayout().rollout(s, _rng(0)) == 1
