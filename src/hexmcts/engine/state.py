"""GameState: 9x9 Hex with edge-walls, incremental win detection (architecture D4/D5)."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .dsu import DSU
from .geometry import raw_neighbors, to_rc
from .walls import Walls, generate_walls

PlayerId = int   # 1 = VERTICAL (top<->bottom), 2 = HORIZONTAL (left<->right)
Move = int       # flattened cell index r*n + c


@dataclass(frozen=True)
class HexConfig:
    size: int = 9
    n_walls: int = 0


class GameState:
    __slots__ = ("n", "board", "current_player", "walls", "_dsu",
                 "_TOP", "_BOTTOM", "_LEFT", "_RIGHT", "_winner", "_n_empty", "_undo")

    def __init__(self, n: int, walls: Walls) -> None:
        self.n = n
        self.walls = walls
        self.board = np.zeros(n * n, dtype=np.int8)
        self.current_player: PlayerId = 1
        v = n * n
        self._TOP, self._BOTTOM, self._LEFT, self._RIGHT = v, v + 1, v + 2, v + 3
        self._dsu = DSU(n * n + 4)
        self._winner: PlayerId | None = None
        self._n_empty = n * n
        self._undo: list[tuple] = []

    @classmethod
    def new_game(cls, config: HexConfig, seed: int) -> GameState:
        rng = np.random.default_rng(seed)
        walls = generate_walls(config.size, config.n_walls, rng)
        return cls(config.size, walls)

    # --- queries ---
    def legal_moves(self) -> list[Move]:
        return [i for i in range(self.n * self.n) if self.board[i] == 0]

    def neighbors(self, cell: Move) -> Iterator[Move]:
        for nb in raw_neighbors(cell, self.n):
            if not self.walls.blocks(cell, nb):
                yield nb

    def is_terminal(self) -> bool:
        # Terminal on a win OR a full board. With walls (edges removed) the classic Hex
        # no-draw theorem no longer holds, so a full board may have no winner (a draw).
        return self._winner is not None or self._n_empty == 0

    def winner(self) -> PlayerId | None:
        """Winning player, or None if the game is not decided OR ended in a draw.
        Use is_draw() / is_terminal() to distinguish 'undecided' from 'drawn'."""
        return self._winner

    def is_draw(self) -> bool:
        return self._n_empty == 0 and self._winner is None

    # --- internal placement shared by make/apply ---
    def _virtual_edges(self, cell: Move, player: PlayerId) -> tuple[int, ...]:
        r, c = to_rc(cell, self.n)
        if player == 1:
            edges = ()
            if r == 0:
                edges += (self._TOP,)
            if r == self.n - 1:
                edges += (self._BOTTOM,)
            return edges
        edges = ()
        if c == 0:
            edges += (self._LEFT,)
        if c == self.n - 1:
            edges += (self._RIGHT,)
        return edges

    def _place(self, cell: Move, log: list | None) -> None:
        player = self.current_player
        self.board[cell] = player
        self._n_empty -= 1
        for nb in self.neighbors(cell):
            if self.board[nb] == player:
                self._dsu.union(cell, nb, log)
        for v in self._virtual_edges(cell, player):
            self._dsu.union(cell, v, log)
        if player == 1 and self._dsu.connected(self._TOP, self._BOTTOM):
            self._winner = 1
        elif player == 2 and self._dsu.connected(self._LEFT, self._RIGHT):
            self._winner = 2
        self.current_player = 2 if player == 1 else 1

    # --- functional API ---
    def apply(self, move: Move) -> GameState:
        c = self.clone()
        c._place(move, log=None)
        return c

    def clone(self) -> GameState:
        c = GameState.__new__(GameState)
        c.n = self.n
        c.walls = self.walls           # immutable, shared
        c.board = self.board.copy()
        c.current_player = self.current_player
        c._TOP, c._BOTTOM = self._TOP, self._BOTTOM
        c._LEFT, c._RIGHT = self._LEFT, self._RIGHT
        c._dsu = self._dsu.copy()
        c._winner = self._winner
        c._n_empty = self._n_empty
        c._undo = []
        return c

    # --- mutating fast path ---
    def make(self, move: Move) -> None:
        log = self._dsu.new_frame()
        prev_winner = self._winner
        self._place(move, log)
        self._undo.append((move, log, prev_winner))

    def undo(self) -> None:
        move, log, prev_winner = self._undo.pop()
        # int() keeps current_player a plain Python int (board is int8); a numpy scalar
        # would leak into result records / JSON downstream.
        self.current_player = int(self.board[move])  # the player who had moved
        self.board[move] = 0
        self._n_empty += 1
        self._dsu.rollback(log)
        self._winner = prev_winner
