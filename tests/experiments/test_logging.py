import csv

from hexmcts.experiments.logging import (
    CSV_COLUMNS,
    SCHEMA_VERSION,
    append_rows,
    existing_row_keys,
    read_rows,
    row_key,
)

EXPECTED_COLUMNS = [
    "run_id",
    "git_sha",
    "schema_version",
    "pairing_id",
    "wall_set",
    "n_walls",
    "board_size",
    "game_index",
    "swap",
    "game_seed",
    "player_a_key",
    "player_b_key",
    "sims_a",
    "sims_b",
    "p1_key",
    "winner_player",  # 1 or 2; 0 = draw sentinel
    "winner_key",  # player key of winner, or "draw"
    "a_score",  # A's score: 1 win, 0.5 draw, 0 loss
    "is_draw",  # 1 if the game was a draw, else 0
    "move_count",
    "a_total_move_time_s",
    "b_total_move_time_s",
    "a_avg_move_time_s",
    "b_avg_move_time_s",
    "a_total_sims",
    "b_total_sims",
    "duration_s",
]


def test_csv_columns_pinned_exactly():
    # Any change to the schema MUST bump SCHEMA_VERSION and update this test.
    assert CSV_COLUMNS == EXPECTED_COLUMNS


def test_schema_version_is_two():
    assert SCHEMA_VERSION == 2


def _sample_row(**overrides):
    row = {
        "run_id": "run-1",
        "git_sha": "abc123",
        "schema_version": SCHEMA_VERSION,
        "pairing_id": "uct_vs_heuristic",
        "wall_set": "A",
        "n_walls": 0,
        "board_size": 9,
        "game_index": 0,
        "swap": 0,
        "game_seed": 1234567890,
        "player_a_key": "uct",
        "player_b_key": "heuristic",
        "sims_a": 500,
        "sims_b": 0,
        "p1_key": "uct",
        "winner_player": 1,
        "winner_key": "uct",
        "a_score": 1,
        "is_draw": 0,
        "move_count": 41,
        "a_total_move_time_s": 1.5,
        "b_total_move_time_s": 0.2,
        "a_avg_move_time_s": 0.07,
        "b_avg_move_time_s": 0.01,
        "a_total_sims": 10000,
        "b_total_sims": 0,
        "duration_s": 1.8,
    }
    row.update(overrides)
    return row


def test_append_creates_header_then_round_trips(tmp_path):
    path = tmp_path / "out.csv"
    append_rows(path, [_sample_row()])
    append_rows(path, [_sample_row(game_index=1, swap=1)])

    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        data_rows = list(reader)
    assert header == CSV_COLUMNS  # exact order, written once
    assert len(data_rows) == 2

    parsed = read_rows(path)
    assert len(parsed) == 2
    assert parsed[0]["pairing_id"] == "uct_vs_heuristic"


def test_existing_row_keys_dedupes_on_run_config_index_swap(tmp_path):
    path = tmp_path / "out.csv"
    r0 = _sample_row()
    r1 = _sample_row(game_index=1, swap=1)
    append_rows(path, [r0, r1])
    keys = existing_row_keys(path)
    assert row_key(r0) in keys
    assert row_key(r1) in keys
    # row_key is (run_id, pairing_id, wall_set, sims_a, sims_b, game_index, swap)
    assert row_key(r0) == ("run-1", "uct_vs_heuristic", "A", 500, 0, 0, 0)
