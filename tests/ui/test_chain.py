from hexmcts.engine import GameState, HexConfig, to_index
from hexmcts.ui.chain import winning_chain


def test_winning_chain_empty_when_no_winner():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    assert winning_chain(s) == []


def test_winning_chain_for_vertical_p1_connection():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    for r in range(8):
        s = s.apply(to_index(r, 4, 9))   # P1 builds column 4 (top<->bottom)
        s = s.apply(to_index(r, 0, 9))   # P2 plays harmlessly in column 0
    s = s.apply(to_index(8, 4, 9))       # P1 completes the connection and wins
    assert s.winner() == 1
    chain = winning_chain(s)
    assert chain, "expected a non-empty winning chain"
    assert all(s.board[m] == 1 for m in chain)        # all winner's stones
    rows = {m // 9 for m in chain}
    assert 0 in rows and 8 in rows                    # spans both goal edges
    assert all(m % 9 == 4 for m in chain)             # only column 4 is filled for P1
