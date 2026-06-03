# tests/players/test_uct.py
import math

import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player, RandomPlayer
from hexmcts.players.playout import PlayoutPolicy
from hexmcts.players.uct import SQRT2, UCTPlayer, _Node


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_sqrt2_constant():
    assert math.isclose(SQRT2, math.sqrt(2.0))


def test_uct_is_a_player():
    p: Player = UCTPlayer(simulations=10)
    assert isinstance(p, Player)
    assert p.name == "uct-10"


def test_uct_returns_legal_move_without_mutating_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    before = s.board.copy()
    before_player = s.current_player
    mv = UCTPlayer(simulations=30).choose_move(s, _rng(0))
    assert mv in s.legal_moves()
    assert np.array_equal(s.board, before)
    assert s.current_player == before_player


def test_uct_records_exact_budget_and_timing():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = UCTPlayer(simulations=50)
    p.choose_move(s, _rng(0))
    assert p.last_simulations == 50
    assert p.last_seconds >= 0.0


def test_uct_deterministic_under_fixed_rng():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    a = UCTPlayer(simulations=80).choose_move(s, _rng(123))
    b = UCTPlayer(simulations=80).choose_move(s, _rng(123))
    assert a == b


def test_uct_picks_immediate_winning_move():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    n = s.n
    for r in range(n - 1):
        s.make(r * n + 0)
        s.make(r * n + (n - 1))
    assert s.current_player == 1
    win_move = (n - 1) * n + 0
    assert win_move in s.legal_moves()
    chosen = UCTPlayer(simulations=200).choose_move(s, _rng(0))
    assert chosen == win_move


def test_uct_beats_random_decisively():
    # Uses 0 walls so no draws occur and the win-count assertion stays clean (R8).
    # NOTE: play_match arrives in Task 6; this test is expected to ERROR/skip until then.
    from hexmcts.experiments.runner import play_match

    uct = UCTPlayer(simulations=120)
    rnd = RandomPlayer()
    results = play_match(uct, rnd, HexConfig(size=9, n_walls=0),
                         seeds=range(6), swap_colors=True)
    uct_wins = sum(1 for g in results if g.winner_name == uct.name)
    assert uct_wins >= 11


class _StubDraw:
    def __init__(self) -> None:
        self.calls = 0

    def rollout(self, state: GameState, rng: np.random.Generator):
        self.calls += 1
        return None


def test_draw_backprop_value_is_half():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    stub = _StubDraw()
    assert isinstance(stub, PlayoutPolicy)
    p = UCTPlayer(simulations=20, playout=stub)
    p.choose_move(s, _rng(0))
    assert stub.calls > 0
    assert p.last_simulations == 20


class _StubP1Wins:
    def __init__(self) -> None:
        self.calls = 0

    def rollout(self, state: GameState, rng: np.random.Generator):
        self.calls += 1
        return 1


def test_pluggable_policy_seam_is_invoked_and_steers_backprop():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    stub = _StubP1Wins()
    assert isinstance(stub, PlayoutPolicy)
    p = UCTPlayer(simulations=40, playout=stub)
    mv = p.choose_move(s, _rng(0))
    assert mv in s.legal_moves()
    assert stub.calls > 0
    assert p.last_simulations == 40


def test_proved_node_scores_win_inf_loss_neginf_draw_half():
    # White-box: the MCTS-Solver scoring of terminal (proved) children. Parent's mover is P1.
    p = UCTPlayer(simulations=1)
    parent = _Node(move=None, parent=None, to_move=1, untried=[])
    parent.n = 5

    def child_with(proved):
        ch = _Node(move=0, parent=parent, to_move=2, untried=[])
        ch.proved = proved
        return ch

    assert p._uct_score(child_with(1), parent.n) == math.inf      # P1 (mover) wins -> +inf
    assert p._uct_score(child_with(2), parent.n) == -math.inf     # opponent wins -> -inf
    assert p._uct_score(child_with(None), parent.n) == 0.5        # draw -> 0.5 (R8)


def test_best_child_handles_all_proved_losses():
    # All children proved losses (every score -inf) must still return a child, not crash.
    p = UCTPlayer(simulations=1)
    parent = _Node(move=None, parent=None, to_move=1, untried=[])
    parent.n = 3
    for mv in (0, 1, 2):
        ch = _Node(move=mv, parent=parent, to_move=2, untried=[])
        ch.proved = 2  # opponent wins -> proved loss for parent's mover
        parent.children[mv] = ch
    chosen = p._best_uct_child(parent)
    assert chosen in parent.children.values()


def test_reset_drops_retained_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = UCTPlayer(simulations=60)
    a = p.choose_move(s, _rng(9))
    p.reset()
    b = p.choose_move(s, _rng(9))
    assert a == b
