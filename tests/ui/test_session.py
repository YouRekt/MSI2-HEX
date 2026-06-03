import csv
from unittest.mock import patch

from hexmcts.engine import GameState, HexConfig
from hexmcts.ui.session import (
    SESSION_COLUMNS,
    WALL_CONFIGS,
    append_session_row,
    build_session_row,
)


def _finished_p1_win():
    # Drive a quick deterministic P1 vertical win (fill column 0) on a wall-free board.
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    n = s.n
    for r in range(n):
        s = s.apply(r * n + 0)             # P1 plays column 0
        if r < n - 1:
            s = s.apply(r * n + (n - 1))   # P2 filler in column 8
    return s


def test_columns_exact_and_ordered():
    assert SESSION_COLUMNS == [
        "timestamp", "tester_id", "seed", "wall_config", "n_walls", "ai_variant",
        "human_player", "winner", "human_won", "n_moves", "game_time_s",
        "difficulty_rating",
    ]


def test_wall_config_map():
    assert WALL_CONFIGS == {"A": 0, "B": 5, "C": 10, "D": 15}


def test_build_row_has_exact_keys_and_values():
    state = _finished_p1_win()
    row = build_session_row(
        state=state,
        tester_id="jc",
        seed=1,
        wall_config="A",
        ai_variant="Random",
        human_player=1,
        n_moves=17,
        game_time_s=42.5,
        difficulty_rating=3,
    )
    assert list(row.keys()) == SESSION_COLUMNS
    assert row["tester_id"] == "jc"
    assert row["seed"] == 1
    assert row["wall_config"] == "A"
    assert row["n_walls"] == 0
    assert row["ai_variant"] == "Random"
    assert row["human_player"] == 1
    assert row["winner"] == 1
    assert row["human_won"] is True
    assert row["n_moves"] == 17
    assert row["game_time_s"] == 42.5
    assert row["difficulty_rating"] == 3
    # timestamp is ISO-8601 parseable
    from datetime import datetime
    datetime.fromisoformat(row["timestamp"])


def test_human_won_false_when_ai_wins():
    state = _finished_p1_win()  # winner == 1
    row = build_session_row(
        state=state, tester_id="jc", seed=1, wall_config="A",
        ai_variant="UCT", human_player=2, n_moves=17, game_time_s=10.0,
        difficulty_rating=5,
    )
    assert row["winner"] == 1
    assert row["human_player"] == 2
    assert row["human_won"] is False


def test_draw_produces_winner_zero_and_human_won_false():
    # Simulate a terminal draw: is_terminal() True, winner() None, is_draw() True.
    # Uses unittest.mock (stdlib) instead of pytest-mock since pytest-mock is not installed.
    state = _finished_p1_win()
    with patch.object(type(state), "winner", return_value=None):
        row = build_session_row(
            state=state, tester_id="jc", seed=1, wall_config="C",
            ai_variant="UCT", human_player=1, n_moves=81, game_time_s=120.0,
            difficulty_rating=4,
        )
    assert row["winner"] == 0        # draw sentinel
    assert row["human_won"] is False


def test_append_writes_header_once(tmp_path):
    state = _finished_p1_win()
    path = tmp_path / "ui_sessions.csv"
    row = build_session_row(
        state=state, tester_id="jc", seed=1, wall_config="B",
        ai_variant="Random", human_player=1, n_moves=5, game_time_s=1.0,
        difficulty_rating=2,
    )
    append_session_row(path, row)
    append_session_row(path, row)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == SESSION_COLUMNS      # header written exactly once
    assert len(rows) == 3                  # header + 2 data rows
    assert rows[1][3] == "B"
    assert rows[1][4] == "5"               # n_walls for config B
