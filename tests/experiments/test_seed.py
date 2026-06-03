from hexmcts.experiments.logging import derive_game_seed


def test_same_inputs_same_seed():
    a = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    b = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    assert a == b


def test_seed_is_64_bit_nonnegative_int():
    s = derive_game_seed(1, "p", "A", 1, 1, 0)
    assert isinstance(s, int)
    assert 0 <= s < (1 << 64)


def test_seed_does_not_depend_on_swap():
    # D9 R7: swap is NOT a seed input — both orientations of a logical game share a seed
    # (and therefore the identical wall layout). derive_game_seed has no swap parameter;
    # the sweep computes one seed per (config, game_index) and reuses it for swap 0 and 1.
    import inspect
    assert "swap" not in inspect.signature(derive_game_seed).parameters


def test_game_index_changes_seed():
    s0 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    s1 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 4)
    assert s0 != s1


def test_run_seed_changes_seed():
    s0 = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    s1 = derive_game_seed(43, "uct_vs_heuristic", "A", 500, 0, 3)
    assert s0 != s1


def test_config_fields_change_seed():
    base = derive_game_seed(42, "uct_vs_heuristic", "A", 500, 0, 3)
    assert base != derive_game_seed(42, "rave_vs_uct", "A", 500, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "B", 500, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "A", 2000, 0, 3)
    assert base != derive_game_seed(42, "uct_vs_heuristic", "A", 500, 1, 3)
