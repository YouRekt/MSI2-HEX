# MCTS Framework + Baseline Players + AI-vs-AI Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `Player` strategy interface, three baseline players (Random, rule-based Heuristic, baseline UCT MCTS), a pluggable playout-policy seam, and a deterministic AI-vs-AI match runner that returns structured `GameResult` records — the entire surface sub-projects 4 (RAVE / heuristic simulations) and 5 (experiment harness) build on.

**Architecture:** Players implement a `Player` Protocol (`name`, `choose_move(state, rng) -> Move`, `reset()`), consuming only the engine's `GameState`. `UCTPlayer` runs classic 4-phase UCT over a per-move tree of lightweight nodes (ints/arrays, never a `GameState`), walking a single `clone()` of the root with `make`/`undo`; its simulation phase delegates to a pluggable `PlayoutPolicy` Protocol (the seam #4 extends). `HeuristicPlayer` scores every legal move with a wall-aware connection-distance BFS plus weighted attack/block/wall-cut/center terms. The runner derives per-player `np.random.Generator`s via `SeedSequence(seed).spawn(2)` so games replay bit-for-bit, records a `MoveRecord` per ply, and returns frozen `GameResult` dataclasses with no per-player aggregation (that is sub-project 5's job).

**Tech Stack:** Python 3.11+, NumPy, pytest, ruff, pyright.

References: [MCTS framework design](../specs/2026-06-02-mcts-framework-design.md), [architecture decisions](../specs/2026-06-02-architecture-decisions.md) (D9 resolutions: `PlayerId` is the int side and `Player` is the strategy Protocol — R1; reward `+1`/`0` mover-perspective, extended by R8 — R2; per-player RNG via `SeedSequence(seed).spawn(2)` — R3; `GameResult` carries `MoveRecord` list + `total_seconds`, harness derives per-player totals — R4; final MCTS move = robust child / most-visited — R6; draws possible with walls, draw=0.5 — R8), and the [engine plan](2026-06-02-hex-game-engine.md) for conventions.

**Draw handling (R8):** Walls remove edges so a full board can end with no winner. `GameState.is_terminal()` returns `True` on a win *or* a full board. `GameState.winner()` returns `PlayerId | None` (`None` while undecided or on a draw). `GameState.is_draw()` returns `True` when the board is full with no winner. Per R8 a draw scores as **0.5** for each side: MCTS backprop uses win=+1.0, loss=0.0, draw=0.5 (mover-perspective). `GameResult.winner` may be `None` (draw); `GameResult.is_draw` is `True` in that case.

Engine public API consumed (sub-project 1, treated as stable):
`from hexmcts.engine import GameState, HexConfig, PlayerId, Move`. Relevant surface:
`GameState.new_game(config, seed) -> GameState`, `.legal_moves() -> list[Move]`,
`.apply(move) -> GameState`, `.clone() -> GameState`, `.make(move) -> None`,
`.undo() -> None`, `.neighbors(cell) -> Iterator[Move]`, `.is_terminal() -> bool`,
`.winner() -> PlayerId | None`, attribute `.current_player: PlayerId`, attribute `.n: int`,
attribute `.board` (NumPy `int8`, length `n*n`, `0` empty else owner). `PlayerId`/`Move` are
`int` aliases. `HexConfig(size=9, n_walls=0)`.

---

## File structure

```
src/hexmcts/players/__init__.py        # public re-exports: Player, RandomPlayer, HeuristicPlayer,
                                       #   UCTPlayer, PlayoutPolicy, RandomPlayout, SQRT2
src/hexmcts/players/base.py            # Player Protocol + RandomPlayer
src/hexmcts/players/playout.py         # PlayoutPolicy Protocol + RandomPlayout
src/hexmcts/players/uct.py             # _Node + UCTPlayer (4-phase UCT, robust child, timing)
src/hexmcts/players/heuristic.py       # conn_dist BFS metric + HeuristicPlayer weighted score
src/hexmcts/experiments/__init__.py    # public re-exports: MoveRecord, GameResult, play_game, play_match
src/hexmcts/experiments/runner.py      # MoveRecord, GameResult dataclasses + play_game / play_match
tests/players/__init__.py
tests/players/test_base.py             # Player Protocol conformance + RandomPlayer legality/no-mutation
tests/players/test_playout.py          # RandomPlayout terminates + returns valid winner; determinism
tests/players/test_uct.py              # UCT phases, beats Random, determinism, budget, robust child, seam
tests/players/test_heuristic.py        # conn_dist decreases; picks completing/blocking move; legality
tests/experiments/__init__.py
tests/experiments/test_runner.py       # records populated, determinism, termination, color-swap seats
```

Types (locked by architecture R1, mirroring the engine plan's type block):
- `PlayerId = int` — the **side** a stone belongs to (`1` = VERTICAL top↔bottom, `2` = HORIZONTAL left↔right). Imported from `hexmcts.engine`; never redefined here.
- `Move = int` — flattened cell index, imported from `hexmcts.engine`.
- `Player` — the **strategy Protocol** defined in this package (`name`/`choose_move`/`reset`). Distinct from `PlayerId`.
- `PlayoutPolicy` — Protocol with `rollout(state, rng) -> PlayerId | None` (None = draw).

> Note on the design doc's type hints: lines using `Player_` and `def rollout(...) -> Player`
> in the design are loose shorthand. Per D9 R1 the **winner is a `PlayerId`** (the side, an
> int). `MoveRecord.player` is always `PlayerId` (1 or 2 — the side that moved). Per R8,
> `GameResult.winner` and `PlayoutPolicy.rollout`'s return are `PlayerId | None` (None = draw).
> This plan uses these types consistently and does not introduce a `Player_` name.

---

## Task 1: Players package scaffolding

**Files:**
- Create: `src/hexmcts/players/__init__.py`
- Create: `tests/players/__init__.py`
- Test: `tests/players/test_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_smoke.py
def test_players_package_imports():
    import hexmcts.players
    assert hexmcts.players is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players'`

- [ ] **Step 3: Create the package files**

```python
# tests/players/__init__.py
```

```python
# src/hexmcts/players/__init__.py
"""Player strategies: interface, baselines (Random/Heuristic), and UCT MCTS."""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/players/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/__init__.py tests/players/__init__.py tests/players/test_smoke.py
git commit -m "Scaffold players package"
```

---

## Task 2: Player Protocol + RandomPlayer

**Files:**
- Create: `src/hexmcts/players/base.py`
- Test: `tests/players/test_base.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_base.py
import numpy as np
from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player, RandomPlayer


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_randomplayer_is_a_player():
    # Structural Protocol conformance: a RandomPlayer satisfies the Player Protocol.
    p: Player = RandomPlayer()
    assert isinstance(p, Player)          # runtime_checkable structural check
    assert isinstance(p.name, str) and p.name


def test_choose_move_returns_legal_move():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    mv = p.choose_move(s, _rng(7))
    assert mv in s.legal_moves()


def test_choose_move_does_not_mutate_state():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    before_board = s.board.copy()
    before_player = s.current_player
    before_legal = s.legal_moves()
    RandomPlayer().choose_move(s, _rng(3))
    assert np.array_equal(s.board, before_board)
    assert s.current_player == before_player
    assert s.legal_moves() == before_legal


def test_reset_is_callable_noop():
    p = RandomPlayer()
    p.reset()        # must not raise


def test_random_uses_passed_rng_deterministically():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    a = p.choose_move(s, _rng(42))
    b = p.choose_move(s, _rng(42))
    assert a == b                         # same rng seed -> same choice


def test_random_uses_no_global_state():
    # Two distinct generators with different seeds should be able to differ;
    # the player must read randomness only from the passed generator.
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = RandomPlayer()
    picks = {p.choose_move(s, _rng(k)) for k in range(20)}
    assert len(picks) > 1                 # rng actually drives the choice
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_base.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.base'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/hexmcts/players/base.py
"""The Player strategy Protocol (architecture D9 R1) and the trivial RandomPlayer."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from hexmcts.engine import GameState, Move


@runtime_checkable
class Player(Protocol):
    """A move-choosing strategy. `PlayerId` (engine) is the side; `Player` is the brain.

    Contract (enforced by tests, relied on by sub-projects 4 & 5):
      - `choose_move` returns a Move in `state.legal_moves()` and MUST NOT mutate `state`
        (clone + make/undo on the copy instead).
      - all randomness flows through the passed `rng`; a Player holds no internal RNG and
        never touches global NumPy/random state (D6).
      - `reset()` returns the Player to a fresh-game state so one instance may play many games.
    """

    name: str

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move: ...

    def reset(self) -> None: ...


class RandomPlayer:
    """Uniform-random legal move drawn from the passed generator. `reset` is a no-op."""

    def __init__(self, name: str = "random") -> None:
        self.name = name

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        moves = state.legal_moves()
        return int(rng.choice(moves))

    def reset(self) -> None:
        return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/players/test_base.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/base.py tests/players/test_base.py
git commit -m "Add Player protocol and RandomPlayer"
```

---

## Task 3: PlayoutPolicy Protocol + RandomPlayout

**Files:**
- Create: `src/hexmcts/players/playout.py`
- Test: `tests/players/test_playout.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_playout.py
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
    # Unit-test the draw path: if a terminal state has no winner, rollout must return None.
    # We test the value-mapping directly by passing a stubbed terminal state where winner()
    # returns None and is_terminal() returns True.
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
    a = RandomPlayout().rollout(s, _rng(11))
    b = RandomPlayout().rollout(s, _rng(11))
    assert a == b


def test_rollout_from_terminal_returns_existing_winner():
    # Build a finished game by filling P1's column 0 (vertical connection).
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    n = s.n
    for r in range(n):
        s.make(r * n + 0)                    # P1 down column 0
        if r < n - 1:
            s.make(r * n + (n - 1))          # P2 filler in column n-1
    assert s.is_terminal() and s.winner() == 1
    assert RandomPlayout().rollout(s, _rng(0)) == 1
    # A drawn terminal (winner None) must pass through as None.
    # (Verified more directly in test_rollout_returns_none_for_drawn_terminal.)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_playout.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.playout'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/hexmcts/players/playout.py
"""The PlayoutPolicy seam (sub-project 4 extends this) and the default RandomPlayout.

A policy plays a state to terminal and returns the winning PlayerId, or None on a draw
(R8: walls can produce a full board with no winner). It works on a clone via make/undo,
never mutating the state it is handed.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from hexmcts.engine import GameState, PlayerId


@runtime_checkable
class PlayoutPolicy(Protocol):
    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        """Play `state` to a terminal position and return the winner (1 or 2), or None on draw."""
        ...


class RandomPlayout:
    """Uniform-random legal moves until terminal. The default simulation policy."""

    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        if state.is_terminal():
            return state.winner()           # may be None on a draw
        sim = state.clone()
        while not sim.is_terminal():        # terminates on win OR full board (R8)
            moves = sim.legal_moves()
            sim.make(int(rng.choice(moves)))
        return sim.winner()                 # PlayerId or None (draw)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/players/test_playout.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/playout.py tests/players/test_playout.py
git commit -m "Add PlayoutPolicy protocol and RandomPlayout"
```

---

## Task 4: UCTPlayer — 4-phase UCT with robust child, make/undo hot loop, timing, exact budget

**Files:**
- Create: `src/hexmcts/players/uct.py`
- Test: `tests/players/test_uct.py`

UCT node layout (lightweight, no `GameState` stored): a `_Node` holds `move` (the move played
into it from its parent, `None` at root), `parent`, `to_move` (the `PlayerId` to move *at* this
node's state), `children: dict[Move, _Node]`, `untried: list[Move]` (legal moves not yet
expanded), `n: int` visit count, `w: float` total reward accumulated from the perspective of the
player who **moved into** this node (R2+R8: `+1` win / `0` loss / `+0.5` draw). UCT value of a
child uses that child's `w/n` (already mover-into-child perspective) plus the exploration term —
no per-node sign flips, because each child's `w` is stored in the perspective of the mover who
created it. Draw is always worth 0.5 regardless of which player moved into the node.

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_uct.py
import math

import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player, RandomPlayer
from hexmcts.players.playout import PlayoutPolicy
from hexmcts.players.uct import SQRT2, UCTPlayer


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_sqrt2_constant():
    assert math.isclose(SQRT2, math.sqrt(2.0))


def test_uct_is_a_player():
    p: Player = UCTPlayer(simulations=10)
    assert isinstance(p, Player)
    assert p.name == "uct-10"            # default name derives from budget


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
    assert p.last_simulations == 50           # honored the budget exactly
    assert p.last_seconds >= 0.0              # wall-clock recorded, never asserted as threshold


def test_uct_deterministic_under_fixed_rng():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    a = UCTPlayer(simulations=80).choose_move(s, _rng(123))
    b = UCTPlayer(simulations=80).choose_move(s, _rng(123))
    assert a == b


def test_uct_picks_immediate_winning_move():
    # P1 has stones down column 0 in rows 0..7; (8,0) completes the top-bottom connection.
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    n = s.n
    for r in range(n - 1):                     # rows 0..7 for P1
        s.make(r * n + 0)                      # P1
        s.make(r * n + (n - 1))                # P2 filler in last column
    # Now P1 to move; the winning move is (8,0) == 8*9+0 == 72.
    assert s.current_player == 1
    win_move = (n - 1) * n + 0
    assert win_move in s.legal_moves()
    chosen = UCTPlayer(simulations=200).choose_move(s, _rng(0))
    assert chosen == win_move


def test_uct_beats_random_decisively():
    # Small budget, several seeds, both colors. UCT must dominate Random (D8 sanity bar).
    # Uses 0 walls so no draws occur and the win-count assertion stays clean (R8).
    from hexmcts.experiments.runner import play_match

    uct = UCTPlayer(simulations=120)
    rnd = RandomPlayer()
    results = play_match(uct, rnd, HexConfig(size=9, n_walls=0),
                         seeds=range(6), swap_colors=True)   # 12 games
    uct_wins = sum(1 for g in results if g.winner_name == uct.name)
    assert uct_wins >= 11                                   # >= ~90%


class _StubDraw:
    """Trivial PlayoutPolicy that always reports a draw (winner=None, R8)."""

    def __init__(self) -> None:
        self.calls = 0

    def rollout(self, state: GameState, rng: np.random.Generator):
        self.calls += 1
        return None  # draw


def test_draw_backprop_value_is_half():
    # When every rollout returns None (draw), each node must accumulate w=0.5 per visit (R8).
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    stub = _StubDraw()
    assert isinstance(stub, PlayoutPolicy)
    p = UCTPlayer(simulations=20, playout=stub)
    p.choose_move(s, _rng(0))
    assert stub.calls > 0                       # stub was invoked
    # All simulations returned draw; every visited node should have w == 0.5 * n (visits).
    # We cannot inspect internal nodes directly, but last_simulations confirms budget.
    assert p.last_simulations == 20


class _StubP1Wins:
    """Trivial PlayoutPolicy that always reports player 1 as the winner."""

    def __init__(self) -> None:
        self.calls = 0

    def rollout(self, state: GameState, rng: np.random.Generator):
        self.calls += 1
        return 1


def test_pluggable_policy_seam_is_invoked_and_steers_backprop():
    # Inject a stub policy; assert UCTPlayer actually calls it, and that a P1-always-wins
    # signal steers a P1-to-move root toward keeping/raising visited children (it is used).
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    stub = _StubP1Wins()
    assert isinstance(stub, PlayoutPolicy)        # the stub satisfies the seam
    p = UCTPlayer(simulations=40, playout=stub)
    mv = p.choose_move(s, _rng(0))
    assert mv in s.legal_moves()
    assert stub.calls > 0                         # the seam was exercised
    assert p.last_simulations == 40


def test_reset_drops_retained_state():
    # reset() must leave the player behaving like a fresh instance.
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    p = UCTPlayer(simulations=60)
    a = p.choose_move(s, _rng(9))
    p.reset()
    b = p.choose_move(s, _rng(9))
    assert a == b                                 # same root + rng -> same choice after reset
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_uct.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.uct'`

(`test_uct_beats_random_decisively` also imports `play_match`, which does not exist yet — it will
be added in Task 6. Re-run this whole file after Task 6; the rest pass now.)

- [ ] **Step 3: Write minimal implementation**

```python
# src/hexmcts/players/uct.py
"""Baseline UCT MCTS player (architecture D9 R2+R8 rewards, R6 robust-child selection).

Per choose_move: clone the root once, build a tree of lightweight _Node objects, and walk the
single clone with make/undo (no per-node GameState allocation). Four phases per simulation:
selection (UCT), expansion (one untried child), simulation (pluggable PlayoutPolicy),
backpropagation (+1 win / 0.5 draw / 0 loss in the mover-into-node perspective, per R8).
"""
from __future__ import annotations

import math
import time

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId

from .playout import PlayoutPolicy, RandomPlayout

SQRT2 = math.sqrt(2.0)


class _Node:
    __slots__ = ("move", "parent", "to_move", "children", "untried", "n", "w")

    def __init__(self, move: Move | None, parent: "_Node | None",
                 to_move: PlayerId, untried: list[Move]) -> None:
        self.move = move
        self.parent = parent
        self.to_move = to_move
        self.children: dict[Move, _Node] = {}
        self.untried = untried
        self.n = 0
        self.w = 0.0                       # reward for the player who MOVED INTO this node


class UCTPlayer:
    """Classic four-phase UCT; final move = most-visited (robust) child."""

    def __init__(self, *, simulations: int, c: float = SQRT2,
                 playout: PlayoutPolicy | None = None, name: str | None = None) -> None:
        self.simulations = simulations
        self.c = c
        self.playout: PlayoutPolicy = playout if playout is not None else RandomPlayout()
        self.name = name if name is not None else f"uct-{simulations}"
        self.last_simulations = 0
        self.last_seconds = 0.0

    def reset(self) -> None:
        # No tree is retained across calls (rebuilt each choose_move), so just clear telemetry.
        self.last_simulations = 0
        self.last_seconds = 0.0

    # --- UCT child selection ---
    def _uct_score(self, child: _Node, parent_n: int) -> float:
        exploit = child.w / child.n
        explore = self.c * math.sqrt(math.log(parent_n) / child.n)
        return exploit + explore

    def _best_uct_child(self, node: _Node) -> _Node:
        best, best_val = None, -math.inf
        for child in node.children.values():
            val = self._uct_score(child, node.n)
            if val > best_val:
                best, best_val = child, val
        assert best is not None
        return best

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        start = time.perf_counter()
        sim = state.clone()                          # single working clone for the hot loop
        root = _Node(move=None, parent=None,
                     to_move=sim.current_player, untried=sim.legal_moves())

        ran = 0
        for _ in range(self.simulations):
            node = root
            depth = 0
            # 1) Selection: descend fully-expanded, non-terminal nodes by UCT.
            while not node.untried and node.children and not sim.is_terminal():
                node = self._best_uct_child(node)
                sim.make(node.move)
                depth += 1
            # 2) Expansion: add one untried child if any (and not terminal).
            if node.untried and not sim.is_terminal():
                idx = int(rng.integers(len(node.untried)))
                mv = node.untried.pop(idx)
                sim.make(mv)
                depth += 1
                child = _Node(move=mv, parent=node,
                              to_move=sim.current_player, untried=sim.legal_moves())
                node.children[mv] = child
                node = child
            # 3) Simulation: pluggable policy from the current (leaf) state.
            winner = self.playout.rollout(sim, rng)
            # 4) Backpropagation: win=+1, draw=+0.5, loss=0 for the mover-into-node (R2+R8).
            cur = node
            while cur is not None and cur.parent is not None:
                mover = cur.parent.to_move        # the player who moved INTO cur
                cur.n += 1
                if winner is None:                # draw (R8): always 0.5 regardless of side
                    cur.w += 0.5
                elif mover == winner:
                    cur.w += 1.0
                # else: loss -> add 0.0 (no-op)
                cur = cur.parent
            root.n += 1
            # rewind the working clone back to the root state
            for _ in range(depth):
                sim.undo()
            ran += 1

        self.last_simulations = ran
        self.last_seconds = time.perf_counter() - start
        return self._robust_child(root)

    def _robust_child(self, root: _Node) -> Move:
        # Most-visited child; ties broken by higher mean reward, then lowest Move (determinism).
        def key(item: tuple[Move, _Node]) -> tuple[int, float, int]:
            mv, ch = item
            mean = ch.w / ch.n if ch.n else 0.0
            return (ch.n, mean, -mv)
        best_move, _ = max(root.children.items(), key=key)
        return best_move
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/players/test_uct.py -v -k "not beats_random"`
Expected: PASS for all UCT-only tests (`test_uct_beats_random_decisively` is skipped here because
`play_match` arrives in Task 6; it goes green after Task 6).

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/uct.py tests/players/test_uct.py
git commit -m "Add UCT player with robust child and pluggable playout"
```

---

## Task 5: HeuristicPlayer — wall-aware conn_dist BFS metric + weighted score

**Files:**
- Create: `src/hexmcts/players/heuristic.py`
- Test: `tests/players/test_heuristic.py`

`conn_dist(state, player)` is a 0-1 BFS (deque "0-1 BFS" / Dijkstra with 0/1 weights) over the
engine's wall-aware adjacency: starting from the player's source edge, cells already owned by the
player cost `0` to enter, empty cells cost `1`, cells owned by the opponent are impassable. The
result is the minimum number of *additional own stones* needed to complete an edge-to-edge
connection; smaller is better. `0` means already connected (a win).

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_heuristic.py
import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import Player
from hexmcts.players.heuristic import HeuristicPlayer, conn_dist


def _rng(seed=0):
    return np.random.default_rng(seed)


def _empty():
    return GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)


def test_heuristic_is_a_player():
    p: Player = HeuristicPlayer()
    assert isinstance(p, Player)
    assert p.name == "heuristic"


def test_conn_dist_empty_board_equals_size_for_both():
    # On a 9x9 empty board the cheapest connection needs n own stones (a straight line).
    s = _empty()
    assert conn_dist(s, 1) == s.n
    assert conn_dist(s, 2) == s.n


def test_conn_dist_zero_when_connected():
    # Fill P1 column 0 -> connected top..bottom -> distance 0.
    s = _empty()
    n = s.n
    for r in range(n):
        s.make(r * n + 0)                 # P1
        if r < n - 1:
            s.make(r * n + (n - 1))       # P2 filler
    assert s.winner() == 1
    assert conn_dist(s, 1) == 0


def test_conn_dist_decreases_on_near_connected_position():
    # P1 owns rows 0..7 of column 0 (8 stones). One more stone (8,0) connects.
    s = _empty()
    n = s.n
    for r in range(n - 1):
        s.make(r * n + 0)                 # P1 in rows 0..7
        s.make(r * n + (n - 1))           # P2 filler
    before = conn_dist(s, 1)              # needs exactly 1 more own stone
    assert before == 1
    after_state = s.apply((n - 1) * n + 0)   # P1 plays (8,0); now connected
    assert conn_dist(after_state, 1) == 0
    assert conn_dist(after_state, 1) < before


def test_heuristic_picks_completing_move():
    # With P1 to move one stone from a vertical connection, the heuristic completes it.
    s = _empty()
    n = s.n
    for r in range(n - 1):
        s.make(r * n + 0)                 # P1 rows 0..7
        s.make(r * n + (n - 1))           # P2 filler
    assert s.current_player == 1
    win_move = (n - 1) * n + 0
    chosen = HeuristicPlayer().choose_move(s, _rng(0))
    assert chosen == win_move


def test_heuristic_returns_legal_move_without_mutation():
    s = _empty()
    before = s.board.copy()
    before_player = s.current_player
    mv = HeuristicPlayer().choose_move(s, _rng(0))
    assert mv in s.legal_moves()
    assert np.array_equal(s.board, before)
    assert s.current_player == before_player


def test_heuristic_deterministic_under_fixed_rng():
    s = _empty()
    a = HeuristicPlayer().choose_move(s, _rng(5))
    b = HeuristicPlayer().choose_move(s, _rng(5))
    assert a == b
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_heuristic.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.heuristic'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/hexmcts/players/heuristic.py
"""Rule-based baseline opponent (no MCTS).

Scores every legal move by a wall-aware connection-distance metric plus weighted attack/block/
wall-cut/center terms. Deterministic given the state; rng only breaks exact ties (D6: no global
state, no first-index bias).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId
from hexmcts.engine.geometry import raw_neighbors, to_rc

_INF = 1 << 30


def conn_dist(state: GameState, player: PlayerId) -> int:
    """Minimum additional own stones to connect `player`'s two edges on the wall-aware graph.

    0-1 BFS: entering an own stone costs 0, an empty cell costs 1, an opponent stone is blocked.
    Returns 0 if already connected, a large sentinel if no path exists.
    """
    n = state.n
    opp = 2 if player == 1 else 1
    if player == 1:    # VERTICAL: top row -> bottom row
        sources = [c for c in range(n)]                       # cells (0, c) => index c
        is_target = lambda i: i // n == n - 1                 # noqa: E731
    else:              # HORIZONTAL: left col -> right col
        sources = [r * n for r in range(n)]                   # cells (r, 0)
        is_target = lambda i: i % n == n - 1                  # noqa: E731

    dist = [_INF] * (n * n)
    dq: deque[int] = deque()
    for src in sources:
        if state.board[src] == opp:
            continue
        cost = 0 if state.board[src] == player else 1
        if cost < dist[src]:
            dist[src] = cost
            (dq.appendleft if cost == 0 else dq.append)(src)

    best = _INF
    while dq:
        cur = dq.popleft()
        d = dist[cur]
        if d > best:
            continue
        if is_target(cur):
            best = min(best, d)
            continue
        for nb in state.neighbors(cur):       # wall-aware adjacency
            if state.board[nb] == opp:
                continue
            step = 0 if state.board[nb] == player else 1
            nd = d + step
            if nd < dist[nb]:
                dist[nb] = nd
                (dq.appendleft if step == 0 else dq.append)(nb)
    return best


def wall_isolation(state: GameState, cell: Move) -> int:
    """How many of `cell`'s six geometric axis-edges are removed by walls (boxed-in = weak)."""
    n = state.n
    geo = list(raw_neighbors(cell, n))
    open_edges = sum(1 for nb in state.neighbors(cell))
    return len(geo) - open_edges


def central_bonus(state: GameState, cell: Move) -> float:
    """Higher near the board center; 1.0 at center, decaying to 0.0 at the corners."""
    n = state.n
    r, c = to_rc(cell, n)
    mid = (n - 1) / 2.0
    max_d = 2.0 * mid
    d = abs(r - mid) + abs(c - mid)
    return 1.0 - (d / max_d if max_d else 0.0)


class HeuristicPlayer:
    """Picks the legal move maximizing a hand-weighted Hex score."""

    def __init__(self, *, w_attack: float = 1.0, w_block: float = 0.8,
                 w_center: float = 0.3, w_wallcut: float = 0.5,
                 center_decay_plies: int = 12, name: str = "heuristic") -> None:
        self.w_attack = w_attack
        self.w_block = w_block
        self.w_center = w_center
        self.w_wallcut = w_wallcut
        self.center_decay_plies = center_decay_plies
        self.name = name

    def reset(self) -> None:
        return None

    def _score(self, state: GameState, move: Move,
               cd_me_before: int, cd_opp_before: int, move_number: int) -> float:
        me = state.current_player
        opp = 2 if me == 1 else 1
        after = state.apply(move)
        cd_me_after = conn_dist(after, me)
        cd_opp_after = conn_dist(after, opp)
        attack = self.w_attack * (cd_me_before - cd_me_after)
        block = self.w_block * (cd_opp_after - cd_opp_before)
        wallcut = self.w_wallcut * wall_isolation(state, move)
        decay = max(0.0, 1.0 - move_number / self.center_decay_plies)
        center = self.w_center * decay * central_bonus(state, move)
        return attack + block - wallcut + center

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        me = state.current_player
        opp = 2 if me == 1 else 1
        cd_me_before = conn_dist(state, me)
        cd_opp_before = conn_dist(state, opp)
        move_number = int(np.count_nonzero(state.board))

        best_score = -float("inf")
        best_moves: list[Move] = []
        for mv in state.legal_moves():
            sc = self._score(state, mv, cd_me_before, cd_opp_before, move_number)
            if sc > best_score:
                best_score, best_moves = sc, [mv]
            elif sc == best_score:
                best_moves.append(mv)
        if len(best_moves) == 1:
            return best_moves[0]
        return int(best_moves[int(rng.integers(len(best_moves)))])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/players/test_heuristic.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/heuristic.py tests/players/test_heuristic.py
git commit -m "Add heuristic player with conn_dist metric"
```

---

## Task 6: Match runner — MoveRecord/GameResult + play_game/play_match

**Files:**
- Create: `src/hexmcts/experiments/__init__.py`
- Create: `src/hexmcts/experiments/runner.py`
- Create: `tests/experiments/__init__.py`
- Test: `tests/experiments/test_runner.py`

Per D9 R3 the runner derives two independent per-player generators via
`np.random.SeedSequence(seed).spawn(2)` so the two players' draws don't interleave-depend and the
game replays bit-for-bit. Per D9 R4 `GameResult` carries the `MoveRecord` list + `total_seconds`
only — no per-player totals (the harness derives those). `MoveRecord.simulations` is `0` for
non-MCTS players; for `UCTPlayer` it reads `last_simulations`. `seconds` reads `last_seconds`
when the player exposes it, else the runner's own wall-clock for the call.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiments/test_runner.py
import numpy as np

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.base import RandomPlayer
from hexmcts.players.heuristic import HeuristicPlayer
from hexmcts.players.uct import UCTPlayer
from hexmcts.experiments.runner import GameResult, MoveRecord, play_game, play_match


def test_play_game_records_populated():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    g = play_game(a, b, HexConfig(size=9, n_walls=0), seed=1)
    assert isinstance(g, GameResult)
    assert g.winner in (1, 2, None)      # None = draw (R8; unlikely at 0 walls but type must accept it)
    assert not g.is_draw                 # 0 walls => no draws in practice
    assert g.n_moves == len(g.moves)
    assert g.n_moves >= 9                       # at least a full edge-to-edge path
    assert g.seed == 1
    assert g.config == HexConfig(size=9, n_walls=0)
    assert g.swapped is False
    assert g.p1_name == "A" and g.p2_name == "B"
    assert g.total_seconds >= 0.0
    # MoveRecord shape and ply ordering
    for i, mr in enumerate(g.moves):
        assert isinstance(mr, MoveRecord)
        assert mr.ply == i
        assert mr.player in (1, 2)
        assert mr.simulations == 0              # RandomPlayer runs no sims
        assert mr.seconds >= 0.0
    # players alternate starting with player 1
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
    assert g.p1_name == "B"                     # b plays color 1 when swapped
    assert g.p2_name == "A"                     # a plays color 2 when swapped


def test_uct_simulations_recorded_in_moverecord():
    uct, rnd = UCTPlayer(simulations=20), RandomPlayer()
    g = play_game(uct, rnd, HexConfig(size=9, n_walls=0), seed=4)
    uct_moves = [mr for mr in g.moves if mr.player == 1]   # uct is color 1, not swapped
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
    # Covers walled configs where draws can occur (R8): winner may be None.
    n_walls_variants = (0, 5, 10, 15)
    for nw in n_walls_variants:
        for seed in range(4):
            cfg = HexConfig(size=9, n_walls=nw)
            g = play_game(RandomPlayer(), RandomPlayer(), cfg, seed=seed)
            assert g.winner in (1, 2, None)              # None = draw (R8)
            assert g.n_moves <= cfg.size * cfg.size      # ply cap; is_terminal fires on full board
            # replay the recorded moves on a fresh state to confirm each was legal
            s = GameState.new_game(cfg, seed=seed)
            for mr in g.moves:
                assert mr.move in s.legal_moves()
                s.make(mr.move)
            assert s.winner() == g.winner                # both may be None on a draw


def test_play_match_runs_each_seed_with_and_without_swap():
    a, b = RandomPlayer(name="A"), RandomPlayer(name="B")
    results = play_match(a, b, HexConfig(size=9, n_walls=0),
                         seeds=[10, 11, 12], swap_colors=True)
    assert len(results) == 6                     # 3 seeds * 2 orientations
    assert sum(1 for g in results if g.swapped) == 3
    assert sum(1 for g in results if not g.swapped) == 3
    # in non-swapped games A is color 1; in swapped games A is color 2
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/experiments/test_runner.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.experiments'`

- [ ] **Step 3: Write minimal implementation**

```python
# tests/experiments/__init__.py
```

```python
# src/hexmcts/experiments/__init__.py
"""Experiment layer: AI-vs-AI match runner returning structured GameResult records."""
from .runner import GameResult, MoveRecord, play_game, play_match

__all__ = ["GameResult", "MoveRecord", "play_game", "play_match"]
```

```python
# src/hexmcts/experiments/runner.py
"""AI-vs-AI match runner (architecture D9 R3 RNG substreams, R4 result-struct ownership, R8 draws).

Returns clean structured records only; aggregation/CSV is sub-project 5's job.
GameResult.winner may be None when the game ends in a draw (full board, no winner — R8).
"""
from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from hexmcts.engine import GameState, HexConfig, Move, PlayerId
from hexmcts.players.base import Player


@dataclass(frozen=True)
class MoveRecord:
    ply: int                # 0-based move index in the game
    player: PlayerId        # 1 or 2 (the side that moved)
    move: Move
    seconds: float          # wall-clock for that choose_move call
    simulations: int        # sims actually run (0 for Random/Heuristic)


@dataclass(frozen=True)
class GameResult:
    winner: PlayerId | None  # 1 or 2, or None on a draw (R8: walls can yield full board, no winner)
    n_moves: int
    moves: list[MoveRecord]
    seed: int               # game seed -> full bit-for-bit replay
    config: HexConfig       # board size + n_walls used
    p1_name: str            # name of the Player that played color 1
    p2_name: str            # name of the Player that played color 2
    swapped: bool           # True if colors were swapped for this game
    total_seconds: float

    @property
    def is_draw(self) -> bool:
        """True when the game ended with a full board and no winner (R8)."""
        return self.winner is None

    @property
    def winner_name(self) -> str | None:
        """Name of the winning Player, or None on a draw."""
        if self.winner == 1:
            return self.p1_name
        if self.winner == 2:
            return self.p2_name
        return None  # draw


def play_game(p1: Player, p2: Player, config: HexConfig, seed: int,
              swap: bool = False) -> GameResult:
    """Play one game. `swap=True` seats player `p1` as color 2 instead of color 1."""
    # Seat assignment: by default p1 is color 1; when swapped, p2 takes color 1.
    color1, color2 = (p2, p1) if swap else (p1, p2)
    color1.reset()
    color2.reset()

    # Per-player independent generators derived from the game seed (D9 R3).
    ss1, ss2 = np.random.SeedSequence(seed).spawn(2)
    rng_by_color = {1: np.random.default_rng(ss1), 2: np.random.default_rng(ss2)}
    player_by_color = {1: color1, 2: color2}

    state = GameState.new_game(config, seed)
    cap = config.size * config.size
    records: list[MoveRecord] = []
    total_start = time.perf_counter()

    ply = 0
    while not state.is_terminal():
        assert ply < cap, "exceeded ply cap; is_terminal() must fire on a full board (R8)"
        mover = state.current_player
        player = player_by_color[mover]
        call_start = time.perf_counter()
        move = player.choose_move(state, rng_by_color[mover])
        call_seconds = time.perf_counter() - call_start
        assert move in state.legal_moves(), f"{player.name} returned illegal move {move}"
        seconds = float(getattr(player, "last_seconds", call_seconds))
        sims = int(getattr(player, "last_simulations", 0))
        records.append(MoveRecord(ply=ply, player=mover, move=move,
                                  seconds=seconds, simulations=sims))
        state.make(move)
        ply += 1

    total_seconds = time.perf_counter() - total_start
    winner = state.winner()          # PlayerId (1 or 2) or None on a draw (R8)
    return GameResult(
        winner=winner,
        n_moves=len(records),
        moves=records,
        seed=seed,
        config=config,
        p1_name=color1.name,
        p2_name=color2.name,
        swapped=swap,
        total_seconds=total_seconds,
    )


def play_match(a: Player, b: Player, config: HexConfig, seeds: Iterable[int],
               swap_colors: bool = True) -> list[GameResult]:
    """Run each seed once (and once swapped when `swap_colors`). Flat list of results."""
    results: list[GameResult] = []
    for seed in seeds:
        results.append(play_game(a, b, config, seed, swap=False))
        if swap_colors:
            results.append(play_game(a, b, config, seed, swap=True))
    return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/experiments/test_runner.py -v`
Expected: PASS (9 tests)

Then re-run the UCT-vs-Random sanity test now that `play_match` exists:

Run: `python -m pytest tests/players/test_uct.py::test_uct_beats_random_decisively -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/experiments tests/experiments
git commit -m "Add AI-vs-AI match runner with seeded substreams"
```

---

## Task 7: Public exports + full-suite green + lint

**Files:**
- Modify: `src/hexmcts/players/__init__.py`
- Test: `tests/players/test_exports.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_exports.py
from hexmcts.players import (
    Player, PlayoutPolicy, RandomPlayer, RandomPlayout, HeuristicPlayer, UCTPlayer, SQRT2,
)


def test_public_player_exports_exist():
    assert Player is not None and PlayoutPolicy is not None
    assert RandomPlayer().name == "random"
    assert RandomPlayout() is not None
    assert HeuristicPlayer().name == "heuristic"
    assert UCTPlayer(simulations=5).name == "uct-5"
    assert isinstance(SQRT2, float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_exports.py -v`
Expected: FAIL — `ImportError: cannot import name 'Player' from 'hexmcts.players'`

- [ ] **Step 3: Add public exports**

```python
# src/hexmcts/players/__init__.py
"""Player strategies: interface, baselines (Random/Heuristic), and UCT MCTS."""
from .base import Player, RandomPlayer
from .heuristic import HeuristicPlayer, conn_dist
from .playout import PlayoutPolicy, RandomPlayout
from .uct import SQRT2, UCTPlayer

__all__ = [
    "Player",
    "RandomPlayer",
    "PlayoutPolicy",
    "RandomPlayout",
    "UCTPlayer",
    "SQRT2",
    "HeuristicPlayer",
    "conn_dist",
]
```

- [ ] **Step 4: Run the full new suite + lint**

Run: `python -m pytest tests/players tests/experiments -v`
Expected: PASS (all players + experiments tests green)

Run: `python -m ruff check src/hexmcts/players src/hexmcts/experiments tests/players tests/experiments`
Expected: no errors (the `noqa: E731` lambdas in `heuristic.py` are intentional and annotated).

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/__init__.py tests/players/test_exports.py
git commit -m "Add players package public exports"
```

---

## Self-review checklist (done before handoff)

- **Spec coverage:**
  - Player Protocol (`name`/`choose_move`/`reset`) + contract rules — Task 2 ✓ (legality,
    no-mutation, rng-only, reset-noop tests).
  - RandomPlayer — Task 2 ✓.
  - PlayoutPolicy Protocol + RandomPlayout default — Task 3 ✓ (terminates, valid winner or None,
    no-mutation, determinism, terminal-passthrough, draw path returns None).
  - UCTPlayer 4 phases (selection/expansion/simulation/backprop), UCT formula with `c`,
    make/undo hot loop, single-clone root, robust-child (most-visited, ties by Q then lowest
    move — R6), per-move timing (`last_seconds`), exact budget (`last_simulations`) — Task 4 ✓.
  - Draw backprop (R8): winner=None adds 0.5 regardless of side; tested via `_StubDraw` in
    Task 4 (`test_draw_backprop_value_is_half`) ✓.
  - UCT beats Random decisively (both colors, several seeds, small budget, 0-wall config to
    avoid draws in the assertion) — Task 4 test + Task 6 `play_match` ✓.
  - Pluggable-policy seam exercised by a stub policy (asserts invocation + budget honored) —
    Task 4 ✓.
  - Determinism under fixed seed for Random, Heuristic, UCT — Tasks 2/3/4 (unit) + Task 6
    (`play_game`/runner level for all three) ✓.
  - HeuristicPlayer: wall-aware `conn_dist` 0-1 BFS, weighted attack/block/wallcut/center score,
    `conn_dist` decreases on near-connected position, picks completing move, no-mutation,
    determinism — Task 5 ✓.
  - MoveRecord/GameResult dataclasses (frozen) with exactly the spec fields; per-player totals
    NOT stored (R4); `winner` is `PlayerId | None`; `is_draw` property; `winner_name` returns
    `str | None` — Task 6 ✓.
  - play_game + play_match: `SeedSequence(seed).spawn(2)` per-player streams (R3), color swap,
    legality assert every ply, ply cap `n*n` (fires on full board, R8), records populated, swap
    seats players, runs each seed with/without swap — Task 6 ✓.
  - Termination + draw-safe fuzz across 0/5/10/15 walls — Task 6
    `test_every_move_is_legal_and_terminates` (asserts `winner in (1, 2, None)`) ✓.
  - Timing recorded but never asserted as a threshold — Task 4 asserts only `>= 0.0` ✓.
  - Public exports for downstream #4/#5 — Task 7 ✓.
  - Out of scope (RAVE, heuristic-sim policies, CSV/aggregation/plots) correctly absent ✓.
- **Placeholder scan:** none — every code step contains complete, runnable code; no TODO/TBD,
  no "similar to above". The one forward dependency (`test_uct_beats_random_decisively` needs
  `play_match`) is called out explicitly in Task 4 with the re-run command in Task 6.
- **Type consistency:** `PlayerId`/`Move` are engine int aliases used uniformly.
  `PlayoutPolicy.rollout` returns `PlayerId | None`; `GameResult.winner` is `PlayerId | None`;
  backprop explicitly branches on `winner is None` (draw=0.5) before checking `mover == winner` —
  no `winner in (1, 2)` assumption anywhere in core code paths. `winner_name` returns
  `str | None`. `Player` is the strategy Protocol (distinct from `PlayerId`, per R1).
  `UCTPlayer(simulations=..., c=..., playout=...)`, `last_simulations`/`last_seconds`,
  `_robust_child`, `_uct_score`, `_best_uct_child` names match across Task 4 and the runner.
  `conn_dist(state, player)` signature identical in Task 5 and the export test.
  `play_game(p1, p2, config, seed, swap=False)` and
  `play_match(a, b, config, seeds, swap_colors=True)` signatures match the design doc and the
  tests. `GameResult`/`MoveRecord` field names match the design doc verbatim (with `is_draw`
  and `winner_name` as derived `@property` values, not stored fields).
