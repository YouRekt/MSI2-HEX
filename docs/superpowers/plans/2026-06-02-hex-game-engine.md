# Hex Game Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the dependency-free Hex game core — a 9×9 board with random immutable edge-walls, rule enforcement, fast incremental win detection, and seeded reproducibility — that every other sub-project consumes.

**Architecture:** A `GameState` over a NumPy `int8` board. Hex geometry (6 neighbors in 3 axis-pairs) lives in one module. Walls are blocked edges that `neighbors()` skips. Win detection is an incremental union-find (DSU) with 4 virtual edge-nodes; the search hot path uses `make`/`undo` with a DSU rollback log, while `apply` returns a fresh cloned state.

**Tech Stack:** Python 3.11+, NumPy, pytest, ruff, pyright.

References: [engine design](../specs/2026-06-02-hex-game-engine-design.md), [architecture decisions](../specs/2026-06-02-architecture-decisions.md) (note D9 resolutions: `PlayerId` is the int side; reward `+1/0`; `SeedSequence` RNG).

---

## File structure

```
pyproject.toml                      # package metadata + ruff/pytest/pyright config
src/hexmcts/__init__.py
src/hexmcts/engine/__init__.py      # public re-exports: GameState, HexConfig, Walls, PlayerId, Move, geometry
src/hexmcts/engine/geometry.py      # SIZE-agnostic: index<->(r,c), NEIGHBOR_OFFSETS, AXES, raw_neighbors
src/hexmcts/engine/walls.py         # Walls (frozenset of edge keys), edge_key, generation + solvability
src/hexmcts/engine/dsu.py           # union-find with rollback log
src/hexmcts/engine/state.py         # HexConfig, GameState (legal_moves/apply/clone/make/undo/winner)
tests/engine/test_geometry.py
tests/engine/test_walls.py
tests/engine/test_dsu.py
tests/engine/test_state.py
tests/engine/test_win_detection.py
tests/engine/test_invariants.py
```

Types (locked by architecture D7/R1):
- `PlayerId = int` — values `1` (VERTICAL, top↔bottom) and `2` (HORIZONTAL, left↔right).
- `Move = int` — flattened cell index `r * n + c`, range `[0, n*n)`.

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/hexmcts/__init__.py`
- Create: `src/hexmcts/engine/__init__.py`
- Test: `tests/engine/test_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/engine/test_smoke.py
def test_package_imports():
    import hexmcts
    import hexmcts.engine
    assert hexmcts.engine is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/engine/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts'`

- [ ] **Step 3: Write pyproject + package files**

```toml
# pyproject.toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "hexmcts"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26"]

[project.optional-dependencies]
dev = ["pytest>=8", "ruff>=0.4"]
ui = ["pygame>=2.5"]
analysis = ["pandas>=2.2", "matplotlib>=3.8", "seaborn>=0.13"]

[tool.hatch.build.targets.wheel]
packages = ["src/hexmcts"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
```

```python
# src/hexmcts/__init__.py
"""MCTS in Hex (with walls)."""
```

```python
# src/hexmcts/engine/__init__.py
"""Hex game engine: board, walls, rules, win detection."""
```

- [ ] **Step 4: Install dev deps and run test**

Run: `python -m pip install -e ".[dev]"` then `python -m pytest tests/engine/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/hexmcts tests/engine/test_smoke.py
git commit -m "Scaffold hexmcts package"
```

---

## Task 2: Geometry (coordinates, neighbors, axes)

**Files:**
- Create: `src/hexmcts/engine/geometry.py`
- Test: `tests/engine/test_geometry.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/engine/test_geometry.py
from hexmcts.engine.geometry import (
    to_index, to_rc, in_bounds, raw_neighbors, NEIGHBOR_OFFSETS, AXES,
)

def test_index_roundtrip():
    n = 9
    for r in range(n):
        for c in range(n):
            assert to_rc(to_index(r, c, n), n) == (r, c)

def test_six_offsets_three_axes():
    assert len(NEIGHBOR_OFFSETS) == 6
    assert len(AXES) == 3
    # every axis is a pair of opposite offsets
    for a, b in AXES:
        assert (a[0] == -b[0]) and (a[1] == -b[1])
        assert a in NEIGHBOR_OFFSETS and b in NEIGHBOR_OFFSETS

def test_neighbor_symmetry():
    n = 9
    for cell in range(n * n):
        for nb in raw_neighbors(cell, n):
            assert cell in set(raw_neighbors(nb, n))

def test_corner_has_two_or_three_neighbors():
    n = 9
    # acute corner (0,0) has 2 neighbors on the standard Hex rhombus
    assert len(list(raw_neighbors(to_index(0, 0, n), n))) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/engine/test_geometry.py -v`
Expected: FAIL — `ModuleNotFoundError` / `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/engine/geometry.py
"""Hex geometry for the n x n rhombus board (axial coords: q=col, r=row).

The six neighbours of a cell come in three opposite-direction axis-pairs;
the three pairs are exactly the three wall orientations.
"""
from collections.abc import Iterator

# (dr, dc) for the 6 axial neighbours on a Hex rhombus.
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0),      # axis 0
    (0, -1), (0, 1),      # axis 1
    (-1, 1), (1, -1),     # axis 2
)

# Three axes, each a pair of opposite offsets.
AXES: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((-1, 0), (1, 0)),
    ((0, -1), (0, 1)),
    ((-1, 1), (1, -1)),
)


def to_index(r: int, c: int, n: int) -> int:
    return r * n + c


def to_rc(idx: int, n: int) -> tuple[int, int]:
    return divmod(idx, n)


def in_bounds(r: int, c: int, n: int) -> bool:
    return 0 <= r < n and 0 <= c < n


def raw_neighbors(idx: int, n: int) -> Iterator[int]:
    """Neighbours ignoring walls and occupancy (geometry only)."""
    r, c = to_rc(idx, n)
    for dr, dc in NEIGHBOR_OFFSETS:
        nr, nc = r + dr, c + dc
        if in_bounds(nr, nc, n):
            yield to_index(nr, nc, n)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_geometry.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/engine/geometry.py tests/engine/test_geometry.py
git commit -m "Add hex geometry and neighbor math"
```

---

## Task 3: Walls data structure

**Files:**
- Create: `src/hexmcts/engine/walls.py`
- Test: `tests/engine/test_walls.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/engine/test_walls.py
from hexmcts.engine.geometry import to_index
from hexmcts.engine.walls import Walls, edge_key

def test_edge_key_is_unordered():
    assert edge_key(3, 7) == edge_key(7, 3) == (3, 7)

def test_blocks_is_symmetric():
    w = Walls(frozenset({edge_key(0, 1)}))
    assert w.blocks(0, 1) and w.blocks(1, 0)
    assert not w.blocks(0, 9)

def test_count():
    w = Walls(frozenset({edge_key(0, 1), edge_key(5, 6)}))
    assert len(w) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/engine/test_walls.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/engine/walls.py
"""Walls: immutable set of blocked edges between adjacent cells (architecture D5)."""
from __future__ import annotations

from dataclasses import dataclass


def edge_key(a: int, b: int) -> tuple[int, int]:
    """Unordered edge identity for two adjacent cells."""
    return (a, b) if a < b else (b, a)


@dataclass(frozen=True)
class Walls:
    blocked: frozenset[tuple[int, int]]

    def blocks(self, a: int, b: int) -> bool:
        return edge_key(a, b) in self.blocked

    def __len__(self) -> int:
        return len(self.blocked)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_walls.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/engine/walls.py tests/engine/test_walls.py
git commit -m "Add Walls edge-set structure"
```

---

## Task 4: Wall generation + solvability check

**Files:**
- Modify: `src/hexmcts/engine/walls.py`
- Test: `tests/engine/test_walls.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/engine/test_walls.py  (append)
import numpy as np
import pytest
from hexmcts.engine.walls import generate_walls, BoardGenerationError, both_players_connectable

def test_generate_count_and_determinism():
    n = 9
    w1 = generate_walls(n, 10, np.random.default_rng(42))
    w2 = generate_walls(n, 10, np.random.default_rng(42))
    assert len(w1) == 10
    assert w1.blocked == w2.blocked          # same seed -> identical walls

def test_generated_board_is_solvable():
    n = 9
    for seed in range(20):
        w = generate_walls(n, 15, np.random.default_rng(seed))
        assert both_players_connectable(n, w)

def test_zero_walls():
    w = generate_walls(9, 0, np.random.default_rng(0))
    assert len(w) == 0

def test_impossible_raises():
    # Saturate a tiny board so no layout keeps both players connectable.
    with pytest.raises(BoardGenerationError):
        generate_walls(2, 100, np.random.default_rng(0))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/engine/test_walls.py -v`
Expected: FAIL — `ImportError` for the new names.

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/engine/walls.py  (append)
from collections import deque
from collections.abc import Iterator

import numpy as np

from .geometry import AXES, in_bounds, raw_neighbors, to_index, to_rc

MAX_RETRIES = 1000


class BoardGenerationError(RuntimeError):
    """Raised when no wall layout keeps both players connectable."""


def _all_edges(n: int) -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for idx in range(n * n):
        for nb in raw_neighbors(idx, n):
            edges.add(edge_key(idx, nb))
    return sorted(edges)


def _wall_aware_neighbors(idx: int, n: int, walls: Walls) -> Iterator[int]:
    for nb in raw_neighbors(idx, n):
        if not walls.blocks(idx, nb):
            yield nb


def _path_exists(n: int, walls: Walls, sources: list[int], is_target) -> bool:
    """BFS over the wall-aware graph of the *empty* board (occupancy irrelevant)."""
    seen = set(sources)
    q = deque(sources)
    while q:
        cur = q.popleft()
        if is_target(cur):
            return True
        for nb in _wall_aware_neighbors(cur, n, walls):
            if nb not in seen:
                seen.add(nb)
                q.append(nb)
    return False


def both_players_connectable(n: int, walls: Walls) -> bool:
    # P1 (VERTICAL): top row (r==0) to bottom row (r==n-1).
    p1_src = [to_index(0, c, n) for c in range(n)]
    p1_ok = _path_exists(n, walls, p1_src, lambda i: to_rc(i, n)[0] == n - 1)
    # P2 (HORIZONTAL): left col (c==0) to right col (c==n-1).
    p2_src = [to_index(r, 0, n) for r in range(n)]
    p2_ok = _path_exists(n, walls, p2_src, lambda i: to_rc(i, n)[1] == n - 1)
    return p1_ok and p2_ok


def generate_walls(n: int, n_walls: int, rng: np.random.Generator) -> Walls:
    if n_walls == 0:
        return Walls(frozenset())
    edges = _all_edges(n)
    for _ in range(MAX_RETRIES):
        chosen_rows = rng.choice(len(edges), size=n_walls, replace=False)
        walls = Walls(frozenset(edges[i] for i in chosen_rows))
        if both_players_connectable(n, walls):
            return walls
    raise BoardGenerationError(f"no solvable layout for n={n}, n_walls={n_walls}")
```

Note: `AXES` import is unused here but re-exported via `engine/__init__` in Task 8; ruff will flag it — remove the `AXES` name from this import line, keep only `in_bounds, raw_neighbors, to_index, to_rc`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_walls.py -v`
Expected: PASS (all wall tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/engine/walls.py tests/engine/test_walls.py
git commit -m "Add seeded wall generation with solvability guarantee"
```

---

## Task 5: Union-find with rollback

**Files:**
- Create: `src/hexmcts/engine/dsu.py`
- Test: `tests/engine/test_dsu.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/engine/test_dsu.py
from hexmcts.engine.dsu import DSU

def test_union_find_basic():
    d = DSU(5)
    assert not d.connected(0, 1)
    d.union(0, 1)
    d.union(1, 2)
    assert d.connected(0, 2)
    assert not d.connected(0, 3)

def test_rollback_restores_state():
    d = DSU(5)
    d.union(0, 1)
    log = d.new_frame()
    d.union(1, 2)      # recorded into frame
    d.union(2, 3)
    assert d.connected(0, 3)
    d.rollback(log)
    assert d.connected(0, 1)        # pre-frame union preserved
    assert not d.connected(0, 2)    # frame unions reverted

def test_copy_is_independent():
    d = DSU(5)
    d.union(0, 1)
    e = d.copy()
    e.union(1, 2)
    assert e.connected(0, 2)
    assert not d.connected(0, 2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/engine/test_dsu.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

Union by rank, **no path compression** (so `find` never mutates and rollback only reverts one parent + maybe one rank per union).

```python
# src/hexmcts/engine/dsu.py
"""Union-find with O(1) per-union rollback (no path compression)."""
from __future__ import annotations


class DSU:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def new_frame(self) -> list[tuple[int, int]]:
        """Return a fresh undo log to pass to subsequent unions and rollback()."""
        return []

    def union(self, a: int, b: int, log: list[tuple[int, int]] | None = None) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        # attach rb under ra
        self.parent[rb] = ra
        bumped = 0
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
            bumped = 1
        if log is not None:
            log.append((rb, ra if bumped else -1))

    def rollback(self, log: list[tuple[int, int]]) -> None:
        for rb, bumped_root in reversed(log):
            self.parent[rb] = rb
            if bumped_root != -1:
                self.rank[bumped_root] -= 1
        log.clear()

    def copy(self) -> DSU:
        d = DSU(0)
        d.parent = self.parent.copy()
        d.rank = self.rank.copy()
        return d
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_dsu.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/engine/dsu.py tests/engine/test_dsu.py
git commit -m "Add union-find with rollback for win detection"
```

---

## Task 6: GameState core — board, legal moves, apply, clone

**Files:**
- Create: `src/hexmcts/engine/state.py`
- Test: `tests/engine/test_state.py`

DSU node layout: cells `0..n*n-1`; virtuals `TOP=n*n, BOTTOM=n*n+1, LEFT=n*n+2, RIGHT=n*n+3`.

- [ ] **Step 1: Write the failing test**

```python
# tests/engine/test_state.py
import numpy as np
from hexmcts.engine.state import GameState, HexConfig

def cfg(n_walls=0):
    return HexConfig(size=9, n_walls=n_walls)

def test_new_game_empty_and_p1_to_move():
    s = GameState.new_game(cfg(), seed=1)
    assert s.current_player == 1
    assert len(s.legal_moves()) == 81
    assert not s.is_terminal()
    assert s.winner() is None

def test_apply_is_functional():
    s = GameState.new_game(cfg(), seed=1)
    s2 = s.apply(40)
    assert 40 in s.legal_moves()        # original unchanged
    assert 40 not in s2.legal_moves()
    assert s2.current_player == 2
    assert s.current_player == 1

def test_clone_independent():
    s = GameState.new_game(cfg(), seed=1)
    c = s.clone()
    c.make(40)
    assert 40 in s.legal_moves()

def test_walls_count_matches_config():
    s = GameState.new_game(cfg(n_walls=10), seed=3)
    assert len(s.walls) == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/engine/test_state.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/engine/state.py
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
                 "_TOP", "_BOTTOM", "_LEFT", "_RIGHT", "_winner", "_undo")

    def __init__(self, n: int, walls: Walls) -> None:
        self.n = n
        self.walls = walls
        self.board = np.zeros(n * n, dtype=np.int8)
        self.current_player: PlayerId = 1
        v = n * n
        self._TOP, self._BOTTOM, self._LEFT, self._RIGHT = v, v + 1, v + 2, v + 3
        self._dsu = DSU(n * n + 4)
        self._winner: PlayerId | None = None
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
        return self._winner is not None

    def winner(self) -> PlayerId | None:
        return self._winner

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
        c._undo = []
        return c

    # --- mutating fast path (Task 7) ---
    def make(self, move: Move) -> None:
        log = self._dsu.new_frame()
        prev_winner = self._winner
        self._place(move, log)
        self._undo.append((move, log, prev_winner))

    def undo(self) -> None:
        move, log, prev_winner = self._undo.pop()
        self.current_player = self.board[move]  # the player who had moved
        self.board[move] = 0
        self._dsu.rollback(log)
        self._winner = prev_winner
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_state.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/engine/state.py tests/engine/test_state.py
git commit -m "Add GameState with board, legal moves, apply/clone"
```

---

## Task 7: make/undo round-trip + win detection correctness

**Files:**
- Test: `tests/engine/test_win_detection.py`

(No new production code expected; this task validates Task 6's `make`/`undo` and DSU win logic. If a test fails, fix `state.py`/`dsu.py`.)

- [ ] **Step 1: Write the failing tests**

```python
# tests/engine/test_win_detection.py
import numpy as np
from hexmcts.engine.state import GameState, HexConfig
from hexmcts.engine.geometry import to_index

def cfg():
    return HexConfig(size=9, n_walls=0)

def test_p1_vertical_win():
    # P1 fills an entire column (col 0): connects row0..row8 -> top..bottom.
    s = GameState.new_game(cfg(), seed=1)
    n = s.n
    for r in range(n):
        # P1 move
        s.make(to_index(r, 0, n))
        if r < n - 1:
            # P2 filler move somewhere harmless
            s.make(to_index(r, n - 1, n))
    assert s.winner() == 1

def test_make_undo_roundtrip_equals_apply():
    s = GameState.new_game(cfg(), seed=7)
    moves = [40, 41, 30, 50, 31]
    # functional chain
    f = s
    for m in moves:
        f = f.apply(m)
    # mutating chain then undo back to start
    snapshot_board = s.board.copy()
    for m in moves:
        s.make(m)
    assert np.array_equal(s.board, f.board)
    assert s.current_player == f.current_player
    assert s.winner() == f.winner()
    for _ in moves:
        s.undo()
    assert np.array_equal(s.board, snapshot_board)
    assert s.current_player == 1
    assert s.winner() is None

def _bfs_win(state, player) -> bool:
    # Independent oracle: BFS over same-color, wall-aware adjacency between the player's edges.
    n = state.n
    from collections import deque
    if player == 1:
        src = [to_index(0, c, n) for c in range(n) if state.board[to_index(0, c, n)] == 1]
        target = lambda i: i // n == n - 1
    else:
        src = [to_index(r, 0, n) for r in range(n) if state.board[to_index(r, 0, n)] == 2]
        target = lambda i: i % n == n - 1
    seen, q = set(src), deque(src)
    while q:
        cur = q.popleft()
        if target(cur):
            return True
        for nb in state.neighbors(cur):
            if nb not in seen and state.board[nb] == player:
                seen.add(nb); q.append(nb)
    return False

def test_dsu_matches_bfs_oracle_on_random_games():
    rng = np.random.default_rng(123)
    for seed in range(15):
        s = GameState.new_game(HexConfig(9, 5), seed=seed)
        while not s.is_terminal():
            mv = int(rng.choice(s.legal_moves()))
            mover = s.current_player
            s.make(mv)
            # after each move, DSU winner must agree with BFS oracle for the mover
            assert (s.winner() == mover) == _bfs_win(s, mover)
        assert s.winner() in (1, 2)
```

- [ ] **Step 2: Run tests to verify they fail (or pass if Task 6 correct)**

Run: `python -m pytest tests/engine/test_win_detection.py -v`
Expected: ideally PASS; if FAIL, the DSU/win logic in `state.py` has a bug — fix it before continuing.

- [ ] **Step 3: Fix any defects**

If `test_make_undo_roundtrip_equals_apply` fails, the most likely cause is `undo` mis-restoring `current_player`: it reads `self.board[move]` *before* clearing it — confirm ordering matches Task 6.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/engine/test_win_detection.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add tests/engine/test_win_detection.py src/hexmcts/engine
git commit -m "Verify win detection vs BFS oracle and make/undo round-trip"
```

---

## Task 8: Invariants (no-draw fuzz, determinism, walls sever) + public exports

**Files:**
- Modify: `src/hexmcts/engine/__init__.py`
- Test: `tests/engine/test_invariants.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/engine/test_invariants.py
import numpy as np
from hexmcts.engine import GameState, HexConfig, Walls, PlayerId, Move  # public API
from hexmcts.engine.geometry import to_index

def test_public_exports_exist():
    assert GameState and HexConfig and Walls
    assert PlayerId is int and Move is int

def test_no_draw_full_board():
    # Fill a wall-free board completely with alternating play; exactly one winner.
    rng = np.random.default_rng(0)
    for seed in range(10):
        s = GameState.new_game(HexConfig(9, 0), seed=seed)
        order = list(range(81))
        rng.shuffle(order)
        for m in order:
            if s.is_terminal():
                break
            if s.board[m] == 0:
                s.make(m)
        assert s.winner() in (1, 2)

def test_determinism_same_seed():
    a = GameState.new_game(HexConfig(9, 12), seed=99)
    b = GameState.new_game(HexConfig(9, 12), seed=99)
    assert a.walls.blocked == b.walls.blocked

def test_wall_severs_connectivity():
    # Place a wall on a specific edge; the two cells must not be neighbors.
    s = GameState.new_game(HexConfig(9, 0), seed=1)
    a, b = to_index(4, 4, 9), to_index(4, 5, 9)
    assert b in set(s.neighbors(a))
    from hexmcts.engine.walls import Walls as W, edge_key
    s2 = GameState(9, W(frozenset({edge_key(a, b)})))
    assert b not in set(s2.neighbors(a))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/engine/test_invariants.py -v`
Expected: FAIL — public names not yet exported from `engine/__init__`.

- [ ] **Step 3: Add public exports**

```python
# src/hexmcts/engine/__init__.py
"""Hex game engine: board, walls, rules, win detection."""
from .geometry import AXES, NEIGHBOR_OFFSETS, raw_neighbors, to_index, to_rc
from .state import GameState, HexConfig, Move, PlayerId
from .walls import BoardGenerationError, Walls, both_players_connectable, edge_key, generate_walls

__all__ = [
    "GameState", "HexConfig", "Move", "PlayerId",
    "Walls", "edge_key", "generate_walls", "both_players_connectable", "BoardGenerationError",
    "AXES", "NEIGHBOR_OFFSETS", "raw_neighbors", "to_index", "to_rc",
]
```

- [ ] **Step 4: Run the full engine suite**

Run: `python -m pytest tests/engine -v`
Expected: PASS (all tasks' tests green)

- [ ] **Step 5: Lint + commit**

```bash
python -m ruff check src/hexmcts tests
git add src/hexmcts/engine/__init__.py tests/engine/test_invariants.py
git commit -m "Add engine invariants tests and public exports"
```

---

## Self-review checklist (done before handoff)

- **Spec coverage:** geometry/neighbors (T2) ✓; walls structure (T3) ✓; seeded generation + BFS/DFS solvability + retry/raise (T4) ✓; board/legal/apply/clone (T6) ✓; DSU incremental win detection with virtual nodes (T5–T7) ✓; make/undo fast path + DSU rollback (T5–T7) ✓; no-draw, determinism, wall-severs, BFS oracle cross-check (T7–T8) ✓; public API surface for downstream (T8) ✓. Performance smoke (random playouts/sec) is intentionally deferred to the MCTS framework plan, where a rollout loop exists to measure.
- **Placeholders:** none — every code step has complete code.
- **Type consistency:** `PlayerId`/`Move` int aliases (R1), `GameState.new_game(HexConfig, seed)`, `make/undo/apply/clone/neighbors/legal_moves/winner/is_terminal` used identically across tasks; `Walls.blocks`/`edge_key`/`generate_walls`/`both_players_connectable` consistent.
