from unittest.mock import patch

from hexmcts.engine import GameState, to_index
from hexmcts.ui.controller import (
    AIResultEvent,
    ClickEvent,
    GameController,
    MenuForm,
    Screen,
)


class ScriptedPlayer:
    """Fake Player that plays a fixed queue of moves; falls back to first legal."""

    name = "Scripted"

    def __init__(self, moves):
        self._all = list(moves)
        self._queue = list(moves)

    def choose_move(self, state, rng):
        while self._queue:
            m = self._queue.pop(0)
            if m in state.legal_moves():
                return m
        return state.legal_moves()[0]

    def reset(self):
        self._queue = list(self._all)


def _start_human_p1(player, seed=1, n_walls=0):
    c = GameController()
    form = MenuForm(
        tester_id="t", seed=seed, wall_config="A", human_player=1, player=player,
    )
    c.start_game(form)
    return c


def test_menu_start_transitions_to_play():
    c = _start_human_p1(ScriptedPlayer([]))
    assert c.screen == Screen.PLAY
    assert c.state.current_player == 1
    assert c.n_moves == 0
    assert c.elapsed_s == 0.0  # timer not started until first move


def test_controller_transitions_to_result_on_draw():
    # With walls a full board can end with no winner (R8). Drive _apply to a terminal
    # draw and assert the controller still reaches RESULT (no win-only assumption).
    c = _start_human_p1(ScriptedPlayer([]))
    move = to_index(4, 4, 9)
    drawn = c.state.apply(move)  # real next state; force it to look like a full-board draw
    with (
        patch.object(GameState, "apply", return_value=drawn),
        patch.object(GameState, "is_terminal", return_value=True),
        patch.object(GameState, "winner", return_value=None),
    ):
        c.handle_click(ClickEvent(c.layout.cell_to_pixel(move)), now=5.0)
        assert c.screen == Screen.RESULT
        assert c.state.winner() is None  # draw, not a player win


def test_legal_human_click_applies_move():
    c = _start_human_p1(ScriptedPlayer([]))
    move = to_index(4, 4, 9)
    px = c.layout.cell_to_pixel(move)
    c.handle_click(ClickEvent(px), now=10.0)
    assert c.state.board[move] == 1
    assert c.n_moves == 1
    assert c.state.current_player == 2     # now AI's turn


def test_illegal_and_offboard_clicks_ignored():
    c = _start_human_p1(ScriptedPlayer([]))
    move = to_index(4, 4, 9)
    px = c.layout.cell_to_pixel(move)
    c.handle_click(ClickEvent(px), now=1.0)        # legal -> applied
    c.handle_click(ClickEvent(px), now=2.0)        # same cell now occupied -> ignored
    c.handle_click(ClickEvent((-999.0, -999.0)), now=3.0)  # off-board -> ignored
    assert c.n_moves == 1
    assert c.state.current_player == 2


def test_timer_starts_first_move_stops_at_terminal():
    # Human P1 fills column 0; AI P2 fills column 8. P1 wins on the 9th human move.
    # Note: with walls, is_terminal() can also fire on a full board with no winner (draw).
    # This test uses a wall-free board and a forced win, so winner() == 1 here.
    ai = ScriptedPlayer([to_index(r, 8, 9) for r in range(9)])
    c = _start_human_p1(ai)
    t = 100.0
    for r in range(9):
        # human move
        c.handle_click(ClickEvent(c.layout.cell_to_pixel(to_index(r, 0, 9))), now=t)
        t += 1.0
        if c.screen == Screen.RESULT:
            break
        # deliver AI move (worker result) for this turn
        token = c.request_ai_move()           # marks pending, returns token
        mv = ai.choose_move(c.state, c.rng)
        c.handle_ai_result(AIResultEvent(mv, token), now=t)
        t += 1.0
    assert c.screen == Screen.RESULT
    assert c.state.winner() == 1
    assert c.n_moves == 17                      # 9 human + 8 ai before P1 connects
    assert c.elapsed_s > 0.0


def test_winner_and_move_count_on_terminal():
    ai = ScriptedPlayer([to_index(r, 8, 9) for r in range(9)])
    c = _start_human_p1(ai)
    t = 0.0
    while c.screen != Screen.RESULT:
        move = to_index(int(c.n_moves // 2), 0, 9)
        c.handle_click(ClickEvent(c.layout.cell_to_pixel(move)), now=t)
        t += 1.0
        if c.screen == Screen.RESULT:
            break
        token = c.request_ai_move()
        mv = ai.choose_move(c.state, c.rng)
        c.handle_ai_result(AIResultEvent(mv, token), now=t)
        t += 1.0
    assert c.state.winner() == 1
    assert c.screen == Screen.RESULT


def test_rng_is_seeded_and_reproducible():
    c1 = _start_human_p1(ScriptedPlayer([]), seed=42)
    c2 = _start_human_p1(ScriptedPlayer([]), seed=42)
    assert c1.rng.integers(0, 10_000) == c2.rng.integers(0, 10_000)


def test_difficulty_sims_mapping():
    from hexmcts.ui.controller import DIFFICULTY_SIMS
    assert DIFFICULTY_SIMS == {"easy": 100, "medium": 500, "hard": 2000}


def test_build_ui_player_types_and_sims():
    from hexmcts.players import (
        HeuristicPlayer,
        UCTHeuristicSimPlayer,
        UCTPlayer,
        UCTRavePlayer,
    )
    from hexmcts.ui.controller import build_ui_player
    p = build_ui_player("uct", "hard")
    assert isinstance(p, UCTPlayer) and p.simulations == 2000
    r = build_ui_player("rave", "medium")
    assert isinstance(r, UCTRavePlayer) and r.simulations == 500
    h = build_ui_player("uct_heur", "easy")
    assert isinstance(h, UCTHeuristicSimPlayer) and "100" in h.name
    assert isinstance(build_ui_player("heuristic", "hard"), HeuristicPlayer)


def test_start_game_builds_player_from_variant_when_none():
    from hexmcts.players import UCTRavePlayer
    from hexmcts.ui.controller import GameController, MenuForm
    c = GameController()
    c.start_game(MenuForm(tester_id="t", seed=1, wall_config="A", human_player=1,
                          ai_variant="rave", difficulty="medium"))
    assert isinstance(c.form.player, UCTRavePlayer)


def test_play_again_resets_state_keeps_form():
    c = _start_human_p1(ScriptedPlayer([]))
    c.handle_click(ClickEvent(c.layout.cell_to_pixel(to_index(4, 4, 9))), now=1.0)
    assert c.n_moves == 1
    form = c.form
    c.play_again()
    assert c.screen == Screen.PLAY
    assert c.n_moves == 0
    assert c.form is form
    assert int(c.state.board.sum()) == 0   # fresh empty board


def test_new_game_returns_to_menu():
    c = _start_human_p1(ScriptedPlayer([]))
    c.new_game()
    assert c.screen == Screen.MENU


def test_set_rating_clamps_to_1_5():
    c = _start_human_p1(ScriptedPlayer([]))
    c.set_rating(3)
    assert c.difficulty_rating == 3
    c.set_rating(9)
    assert c.difficulty_rating == 5
    c.set_rating(0)
    assert c.difficulty_rating == 1


def test_finish_session_row_has_expected_keys_and_values():
    from hexmcts.ui.session import SESSION_COLUMNS
    c = _start_human_p1(ScriptedPlayer([]))
    c.set_rating(4)
    row = c.finish_session_row()
    assert set(row.keys()) == set(SESSION_COLUMNS)
    assert row["difficulty_rating"] == 4
    assert row["ai_variant"] == "uct"     # MenuForm default
    assert row["tester_id"] == "t"
    assert row["human_player"] == 1
