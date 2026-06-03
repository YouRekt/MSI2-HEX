# tests/experiments/test_runner.py
from hexmcts.engine import GameState, HexConfig
from hexmcts.experiments.runner import GameResult, MoveRecord, play_game, play_match
from hexmcts.players.base import RandomPlayer
from hexmcts.players.heuristic import HeuristicPlayer
from hexmcts.players.uct import UCTPlayer


def test_play_game_records_populated():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    g = play_game(a, b, HexConfig(size=9, n_walls=0), seed=1)
    assert isinstance(g, GameResult)
    assert g.winner in (1, 2, None)
    assert not g.is_draw
    assert g.n_moves == len(g.moves)
    assert g.n_moves >= 9
    assert g.seed == 1
    assert g.config == HexConfig(size=9, n_walls=0)
    assert g.swapped is False
    assert g.p1_name == "A" and g.p2_name == "B"
    assert g.total_seconds >= 0.0
    for i, mr in enumerate(g.moves):
        assert isinstance(mr, MoveRecord)
        assert mr.ply == i
        assert mr.player in (1, 2)
        assert mr.simulations == 0
        assert mr.seconds >= 0.0
    assert [mr.player for mr in g.moves[:4]] == [1, 2, 1, 2]


def test_winner_name_helper_matches_seat():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    g = play_game(a, b, HexConfig(size=9, n_walls=0), seed=2)
    if g.is_draw:
        assert g.winner_name is None
    else:
        expected = g.p1_name if g.winner == 1 else g.p2_name
        assert g.winner_name == expected


def test_swap_seats_player_a_as_color_2():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    g = play_game(a, b, HexConfig(size=9, n_walls=0), seed=3, swap=True)
    assert g.swapped is True
    assert g.p1_name == "B"
    assert g.p2_name == "A"


def test_uct_simulations_recorded_in_moverecord():
    uct, rnd = UCTPlayer(simulations=20), RandomPlayer()
    g = play_game(uct, rnd, HexConfig(size=9, n_walls=0), seed=4)
    uct_moves = [mr for mr in g.moves if mr.player == 1]
    assert uct_moves and all(mr.simulations == 20 for mr in uct_moves)


def test_play_game_deterministic_same_seed():
    def run():
        return play_game(RandomPlayer(), HeuristicPlayer(),
                         HexConfig(size=9, n_walls=0), seed=7)
    g1, g2 = run(), run()
    assert g1.winner == g2.winner
    assert [mr.move for mr in g1.moves] == [mr.move for mr in g2.moves]


def test_uct_deterministic_same_seed_via_runner():
    def run():
        return play_game(UCTPlayer(simulations=30), RandomPlayer(),
                         HexConfig(size=9, n_walls=0), seed=8)
    g1, g2 = run(), run()
    assert [mr.move for mr in g1.moves] == [mr.move for mr in g2.moves]
    assert g1.winner == g2.winner


def test_every_move_is_legal_and_terminates_within_cap():
    n_walls_variants = (0, 5, 10, 15)
    for nw in n_walls_variants:
        for seed in range(4):
            cfg = HexConfig(size=9, n_walls=nw)
            g = play_game(RandomPlayer(), RandomPlayer(), cfg, seed=seed)
            assert g.winner in (1, 2, None)
            assert g.n_moves <= cfg.size * cfg.size
            s = GameState.new_game(cfg, seed=seed)
            for mr in g.moves:
                assert mr.move in s.legal_moves()
                s.make(mr.move)
            assert s.winner() == g.winner


def test_play_match_runs_each_seed_with_and_without_swap():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    results = play_match(a, b, HexConfig(size=9, n_walls=0),
                         seeds=[10, 11, 12], swap_colors=True)
    assert len(results) == 6
    assert sum(1 for g in results if g.swapped) == 3
    assert sum(1 for g in results if not g.swapped) == 3
    for g in results:
        if g.swapped:
            assert g.p1_name == "B" and g.p2_name == "A"
        else:
            assert g.p1_name == "A" and g.p2_name == "B"


def test_play_match_no_swap_runs_one_per_seed():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    results = play_match(a, b, HexConfig(size=9, n_walls=0),
                         seeds=[20, 21], swap_colors=False)
    assert len(results) == 2
    assert all(not g.swapped for g in results)
