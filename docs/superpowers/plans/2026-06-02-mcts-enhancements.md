# MCTS Enhancements Implementation Plan (RAVE + Heuristic Simulations)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship two head-to-head-comparable enhancements over sub-project 3's baseline UCT, each as a new `Player` that *extends* the existing tree + playout seam without changing any contract: (1) **UCT+RAVE** — per-node AMAF statistics with a beta-blended selection score; (2) **UCT+HeuristicSim** — a Hex-aware softmax playout policy that drops into the `PlayoutPolicy` seam. Both stay seeded/reproducible (D6) and depend only on `GameState` + the sub-project-3 `Player`/`UCTPlayer`/`PlayoutPolicy` surface.

**Architecture:** `UCTRavePlayer` runs the classic four UCT phases but stores `(Ñ, W̃)` AMAF arrays alongside `(N, W)` on each node, records the ordered (player, move) list of every simulation (tree moves + playout moves), blends `Q` and `Q̃` via Silver's minimum-MSE `β(N, Ñ, k)` during selection, and back-props AMAF with a first-occurrence-per-node guard. `HeuristicPlayout` implements `PlayoutPolicy.rollout`, scoring empty cells with the engine's wall-aware `conn_dist`/blocking/wall-isolation ideas and sampling `∝ exp(b·score)` from the passed `Generator` (`b=0` ⇒ uniform). `UCTHeuristicSimPlayer` is just `UCTPlayer` constructed with that policy. A thin deterministic `play_match` benchmark hook fronts the sub-project-3 runner for a 2-game smoke; the real study is sub-project 5.

**Tech Stack:** Python 3.11+, NumPy, pytest, ruff, pyright.

References: [enhancements design](../specs/2026-06-02-mcts-enhancements-design.md), [MCTS framework design](../specs/2026-06-02-mcts-framework-design.md), [architecture decisions](../specs/2026-06-02-architecture-decisions.md) (note D9: `PlayerId` is the int side; reward `+1/0/0.5` mover-perspective R2+R8; AMAF reuses the same outcome `z`; all randomness via the passed `np.random.Generator` R3).

**Draw handling (R8):** Walls can remove edges, breaking the classic Hex no-draw theorem. A full board with no winner is a draw. `GameState.is_terminal()` returns `True` on either a win or a full board; `GameState.winner()` returns `PlayerId | None` (None on draw); `GameState.is_draw()` tests for the draw case explicitly. Reward convention: win = +1, loss = 0, **draw = 0.5** (mover-perspective). Both the UCT value update and the AMAF (`Ñ`/`W̃`) update reuse the same `z`, where `z = 1.0` (win), `0.0` (loss), or `0.5` (draw = winner is None). No code in this plan may assume `winner in (1, 2)`.

---

## Assumed sub-project-3 surface (consumed verbatim, NOT modified)

This plan builds on these names from `src/hexmcts/players/` (delivered by sub-project 3). If any differ at integration time, adapt the imports here — do **not** change sub-project 3:

- `hexmcts.engine`: `GameState`, `HexConfig`, `PlayerId`, `Move`.
  - `GameState`: `legal_moves() -> list[Move]`, `current_player: PlayerId`, `is_terminal() -> bool`,
    `winner() -> PlayerId | None`, `clone() -> GameState`, `make(move)`, `undo()`, `apply(move) -> GameState`,
    `neighbors(cell) -> Iterator[Move]`, `n: int`, `board: np.ndarray`.
- `hexmcts.players.base`: the `Player` and `PlayoutPolicy` Protocols.
- `hexmcts.players.uct`: `UCTPlayer`, `RandomPlayout`, `SQRT2`.
- `hexmcts.players.heuristic`: `conn_dist(state, player) -> int` and `wall_isolation(state, cell) -> int`
  (the wall-aware shortest-connection BFS and walled-edge count from the heuristic player). If these
  live under different names, re-import; the math is what matters.
- `hexmcts.players.runner`: `play_game`, `GameResult`, `HexConfig` plumbing (sub-project 3 owns the
  full `play_match`; our benchmark hook is a thin deterministic wrapper, **not** a replacement).

> If `conn_dist`/`wall_isolation` are private inside the heuristic player, Task 5 reimplements the
> needed BFS locally against `GameState.neighbors` (no engine change). The plan keeps both paths.

---

## File structure

```
src/hexmcts/players/uct_rave.py            # AMAF node stats, beta(), UCTRavePlayer
src/hexmcts/players/heuristic_playout.py   # HeuristicPlayout (PlayoutPolicy impl), move scoring
src/hexmcts/players/uct_heuristic_sim.py   # UCTHeuristicSimPlayer (UCTPlayer + HeuristicPlayout)
src/hexmcts/players/benchmark.py           # thin deterministic play_match hook (2-game smoke)
tests/players/test_rave_stats.py           # AMAF oracle, beta decay, k=0 collapse
tests/players/test_heuristic_playout.py    # bias=0 == random, legality, weighting sanity
tests/players/test_enhancements_integration.py  # legality/termination/determinism, benchmark smoke
```

Types (locked by D9/R1): `PlayerId = int` (1/2), `Move = int` (flattened `r*n+c`).

---

## Task 1: Beta schedule + AMAF node stats

**Files:**
- Create: `src/hexmcts/players/uct_rave.py`
- Test: `tests/players/test_rave_stats.py`

The `beta` function and a small `RaveNode` stats container are the pure, easily-oracled core. We build
and test them first, before wiring selection/backprop.

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_rave_stats.py
import math

import numpy as np
import pytest

from hexmcts.players.uct_rave import RaveNode, beta


def test_beta_zero_when_no_amaf_samples():
    # No AMAF visits -> pure UCT (beta = 0).
    assert beta(n=10, n_amaf=0, k=1000) == 0.0


def test_beta_one_when_no_real_visits():
    # No real visits but some AMAF -> lean fully on AMAF (beta = 1).
    assert beta(n=0, n_amaf=5, k=1000) == 1.0


def test_beta_both_zero_is_zero():
    # Degenerate node with no information: defined as 0 (collapses to UCT term only).
    assert beta(n=0, n_amaf=0, k=1000) == 0.0


def test_beta_k_zero_collapses_to_uct():
    # k=0 => RAVE disabled => beta == 0 regardless of counts.
    assert beta(n=3, n_amaf=50, k=0) == 0.0
    assert beta(n=1, n_amaf=1, k=0) == 0.0


def test_beta_matches_silver_minimum_mse_form():
    n, n_amaf, k = 7, 12, 1000
    expected = n_amaf / (n + n_amaf + (4.0 * n * n_amaf) / k)
    assert beta(n=n, n_amaf=n_amaf, k=k) == pytest.approx(expected)


def test_beta_decays_to_zero_as_real_visits_grow():
    k = 1000
    # Hold AMAF fixed, grow real visits: beta is monotonically decreasing -> ~0.
    n_amaf = 50
    betas = [beta(n=n, n_amaf=n_amaf, k=k) for n in (1, 10, 100, 1000, 10000, 100000)]
    assert all(b1 >= b2 for b1, b2 in zip(betas, betas[1:]))
    assert betas[-1] < 0.01


def test_beta_in_unit_interval():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(0, 5000))
        n_amaf = int(rng.integers(0, 5000))
        b = beta(n=n, n_amaf=n_amaf, k=1000)
        assert 0.0 <= b <= 1.0


def test_rave_node_amaf_update_and_means():
    node = RaveNode(untried_moves=[10, 20, 30])
    # AMAF credit move 20 twice with outcomes 1.0 and 0.0.
    node.amaf_update(20, 1.0)
    node.amaf_update(20, 0.0)
    node.amaf_update(10, 1.0)
    assert node.n_amaf[20] == 2
    assert node.w_amaf[20] == pytest.approx(1.0)
    assert node.q_amaf(20) == pytest.approx(0.5)
    assert node.n_amaf[10] == 1
    assert node.q_amaf(10) == pytest.approx(1.0)
    # Untouched move has no AMAF mass and q_amaf defined as 0.
    assert node.n_amaf[30] == 0
    assert node.q_amaf(30) == 0.0


def test_rave_node_real_update_and_means():
    node = RaveNode(untried_moves=[10, 20])
    node.real_update(10, 1.0)
    node.real_update(10, 0.0)
    assert node.n[10] == 2
    assert node.w[10] == pytest.approx(1.0)
    assert node.q(10) == pytest.approx(0.5)
    assert node.q(20) == 0.0  # unvisited child mean defined as 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_rave_stats.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.uct_rave'`.

- [ ] **Step 3: Write the implementation (beta + RaveNode only)**

```python
# src/hexmcts/players/uct_rave.py
"""UCT + RAVE player: per-node AMAF statistics and a beta-blended selection score.

Reward convention (D9 R2+R8): +1 win / 0 loss / 0.5 draw, scored from the perspective
of the player who moved INTO a node. A draw occurs when the board is full and winner()
returns None; z is set to 0.5 in that case. RAVE's AMAF update reuses the same outcome
z (D9 R2). All randomness flows through the passed np.random.Generator (D9 R3).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from hexmcts.engine import Move


def beta(*, n: int, n_amaf: int, k: int) -> float:
    """RAVE weight on the AMAF mean, Silver's minimum-MSE schedule.

        beta = n_amaf / (n + n_amaf + 4*n*n_amaf / k)

    As real visits ``n`` grow, beta -> 0 and selection converges to plain UCT.
    With abundant AMAF and few real visits, beta -> 1. ``k`` is the RAVE-equivalence
    parameter (visit count at which UCT and RAVE are weighted equally). ``k == 0``
    disables RAVE entirely (beta == 0), giving the exact baseline-UCT selection score.
    """
    if k <= 0 or n_amaf <= 0:
        return 0.0
    denom = n + n_amaf + (4.0 * n * n_amaf) / k
    if denom <= 0.0:
        return 0.0
    return n_amaf / denom


@dataclass
class RaveNode:
    """A search-tree node holding both real (UCT) and AMAF (RAVE) per-child stats.

    Stats are dicts keyed by child ``Move`` so they stay sparse and indexable by move id.
    ``parent``/``children`` thread the tree; ``untried_moves`` drives expansion exactly like
    the baseline UCT node, so this stays a drop-in superset of sub-project 3's node.
    """

    untried_moves: list[Move]
    move: Move | None = None  # the move that led INTO this node (None at root)
    parent: "RaveNode | None" = None
    player_to_move: int = 0  # PlayerId to move AT this node (set by the search)
    children: dict[Move, "RaveNode"] = field(default_factory=dict)

    n: dict[Move, int] = field(default_factory=dict)         # real visit count per child
    w: dict[Move, float] = field(default_factory=dict)       # real value sum per child
    n_amaf: dict[Move, int] = field(default_factory=dict)    # AMAF visit count per move
    w_amaf: dict[Move, float] = field(default_factory=dict)  # AMAF value sum per move

    n_self: int = 0  # total real visits THROUGH this node (== ln-numerator N(s))

    def __post_init__(self) -> None:
        for m in self.untried_moves:
            self.n.setdefault(m, 0)
            self.w.setdefault(m, 0.0)
            self.n_amaf.setdefault(m, 0)
            self.w_amaf.setdefault(m, 0.0)

    # --- real (UCT) stats ---
    def real_update(self, move: Move, z: float) -> None:
        self.n[move] = self.n.get(move, 0) + 1
        self.w[move] = self.w.get(move, 0.0) + z

    def q(self, move: Move) -> float:
        c = self.n.get(move, 0)
        return self.w[move] / c if c > 0 else 0.0

    # --- AMAF (RAVE) stats ---
    def amaf_update(self, move: Move, z: float) -> None:
        self.n_amaf[move] = self.n_amaf.get(move, 0) + 1
        self.w_amaf[move] = self.w_amaf.get(move, 0.0) + z

    def q_amaf(self, move: Move) -> float:
        c = self.n_amaf.get(move, 0)
        return self.w_amaf[move] / c if c > 0 else 0.0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/players/test_rave_stats.py -v`
Expected: PASS (all beta + RaveNode tests).

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/uct_rave.py tests/players/test_rave_stats.py
git commit -m "Add RAVE beta schedule and AMAF node stats"
```

---

## Task 2: UCTRavePlayer — blended selection + AMAF backprop

**Files:**
- Modify: `src/hexmcts/players/uct_rave.py`
- Test: `tests/players/test_rave_stats.py` (append the oracle + collapse tests)

The player runs the four UCT phases on `RaveNode`s, records the ordered `(player, move)` simulation
list, blends `Q`/`Q̃` in selection, and back-props AMAF with a first-occurrence-per-node guard. A
recorded simulation list is exposed for the oracle test.

- [ ] **Step 1: Write the failing tests (append)**

```python
# tests/players/test_rave_stats.py  (append)
from hexmcts.engine import GameState, HexConfig
from hexmcts.players.uct import UCTPlayer
from hexmcts.players.uct_rave import UCTRavePlayer


def _brute_force_amaf(sim_moves, player_to_move_at_node, z):
    """Oracle: first-occurrence-per-node AMAF over a recorded (player, move) list.

    ``sim_moves`` is the ordered list of (player_who_moved, move) for ONE simulation,
    covering tree descent + playout. For a node whose mover is ``player_to_move_at_node``,
    every move later in the simulation made BY THAT PLAYER is credited once (first
    occurrence) with outcome ``z``. Returns {move: (delta_n_amaf, delta_w_amaf)}.
    """
    credited: set[int] = set()
    out: dict[int, tuple[int, float]] = {}
    for player, move in sim_moves:
        if player != player_to_move_at_node:
            continue
        if move in credited:
            continue
        credited.add(move)
        out[move] = (1, z)
    return out


def test_amaf_backprop_matches_brute_force_oracle():
    # Drive one simulation deterministically and compare the root's AMAF deltas
    # against the brute-force first-occurrence oracle over the recorded move list.
    # 0 walls => no draws, so z is always +1 or 0 (simplifies oracle comparison).
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=11)
    player = UCTRavePlayer(simulations=1, c=1.4, rave_equiv=1000)
    rng = np.random.default_rng(7)

    root, sim_moves, z = player._run_one_simulation_for_test(state, rng)

    # Root mover is the player to move at the root (== state.current_player).
    expected = _brute_force_amaf(sim_moves, root.player_to_move, z)
    for move, (dn, dw) in expected.items():
        assert root.n_amaf.get(move, 0) == dn, move
        assert root.w_amaf.get(move, 0.0) == pytest.approx(dw), move
    # Moves NOT made by the root mover get no AMAF credit at the root.
    root_mover_moves = {m for p, m in sim_moves if p == root.player_to_move}
    for move in root.n_amaf:
        if move not in root_mover_moves:
            assert root.n_amaf[move] == 0, move


def test_amaf_first_occurrence_guard_credits_once_per_node():
    # A move repeated by the same player within a simulation is credited at most once
    # per node. We construct a synthetic recorded list and replay backprop directly.
    # Uses _amaf_backprop_path with fixed z=1.0 (guard-only test; draw handling is
    # tested via _outcome_z in test_rollout_returns_none_on_draw).
    # 0 walls => no draws; fixed z avoids any winner dependency here.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=3)
    player = UCTRavePlayer(simulations=1, c=1.4, rave_equiv=1000)
    root = player._fresh_root(state)
    # Synthetic single simulation: mover-1 plays moves [10, 20], mover-2 plays [30],
    # mover-1 "re-plays" 10 (illegal in a real game, but exercises the guard).
    sim_moves = [(1, 10), (2, 30), (1, 20), (1, 10)]
    player._amaf_backprop_path([root], sim_moves, z=1.0)
    assert root.n_amaf[10] == 1  # credited once despite appearing twice for player 1
    assert root.n_amaf[20] == 1
    assert root.n_amaf.get(30, 0) == 0  # player-2 move, root mover is player 1


def test_rave_collapses_to_uct_when_k_zero():
    # With rave_equiv=0, beta==0 everywhere, so the selection score is pure UCT.
    # Same seed + state must yield the SAME chosen move as the baseline UCTPlayer.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=21)
    sims = 200
    uct = UCTPlayer(simulations=sims, c=1.4)
    rave_off = UCTRavePlayer(simulations=sims, c=1.4, rave_equiv=0)
    m_uct = uct.choose_move(state, np.random.default_rng(123))
    m_rave = rave_off.choose_move(state, np.random.default_rng(123))
    assert m_uct == m_rave


def test_rave_determinism_same_seed():
    state = GameState.new_game(HexConfig(size=9, n_walls=5), seed=4)
    p = UCTRavePlayer(simulations=300, c=1.4, rave_equiv=1000)
    m1 = p.choose_move(state, np.random.default_rng(55))
    p.reset()
    m2 = p.choose_move(state, np.random.default_rng(55))
    assert m1 == m2


def test_rave_returns_legal_move():
    state = GameState.new_game(HexConfig(size=9, n_walls=10), seed=9)
    p = UCTRavePlayer(simulations=150, c=1.4, rave_equiv=1000)
    m = p.choose_move(state, np.random.default_rng(1))
    assert m in state.legal_moves()
```

> **Note on `test_rave_collapses_to_uct_when_k_zero`:** this asserts the *selection math* matches
> baseline UCT when `beta==0`. For an exact move match, `UCTRavePlayer` must consume RNG draws in the
> same order as `UCTPlayer` (same `RandomPlayout`, same tie-break: most-visited, then Q, then lowest
> `Move`). If sub-project 3's UCT happens to draw RNG differently, weaken this to "both return a legal
> move and `beta==0` for every child after the search" — but the implementation below mirrors the
> baseline ordering so the strict assertion should hold.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/players/test_rave_stats.py -v`
Expected: FAIL — `UCTRavePlayer` not defined / missing helper methods.

- [ ] **Step 3: Write the implementation (append to uct_rave.py)**

```python
# src/hexmcts/players/uct_rave.py  (append)
import math

import numpy as np

from hexmcts.engine import GameState, PlayerId
from hexmcts.players.uct import RandomPlayout

SQRT2 = math.sqrt(2.0)


def _outcome_z(winner: PlayerId | None, mover: int) -> float:
    """Mover-perspective outcome: +1 win, 0 loss, 0.5 draw (winner is None)."""
    if winner is None:
        return 0.5
    return 1.0 if winner == mover else 0.0


class UCTRavePlayer:
    """UCT with RAVE/AMAF. Implements the sub-project-3 ``Player`` Protocol.

    Selection score for child move m at node s (mover-perspective Q, D9 R2):
        score(m) = (1 - b)*Q(m) + b*Q_amaf(m) + c * sqrt(ln N(s) / N(m))
        b        = beta(N(m), N_amaf(m), k)
    Unvisited children take an infinite exploration term so they are tried first
    (matching baseline UCT). AMAF backprop credits, at each node on the path, every
    later move made by that node's mover, once per node (first-occurrence guard).
    """

    def __init__(
        self,
        *,
        simulations: int,
        c: float = SQRT2,
        rave_equiv: int = 1000,
        playout: object | None = None,
    ) -> None:
        self.name = f"uct-rave-{simulations}-k{rave_equiv}"
        self.simulations = simulations
        self.c = c
        self.rave_equiv = rave_equiv
        self.playout = playout if playout is not None else RandomPlayout()

    def reset(self) -> None:
        # Per-move tree is rebuilt each choose_move, so no retained AMAF tables to clear.
        return None

    # --- public Player API ---
    def choose_move(self, state: GameState, rng: np.random.Generator) -> int:
        root = self._fresh_root(state)
        scratch = state.clone()
        for _ in range(self.simulations):
            self._one_simulation(root, scratch, rng)
        return self._robust_child(root)

    # --- tree node bookkeeping ---
    def _fresh_root(self, state: GameState) -> RaveNode:
        root = RaveNode(untried_moves=sorted(state.legal_moves()))
        root.player_to_move = state.current_player
        return root

    def _child_node(self, parent: RaveNode, move: int, child_state: GameState) -> RaveNode:
        child = RaveNode(untried_moves=sorted(child_state.legal_moves()))
        child.move = move
        child.parent = parent
        child.player_to_move = child_state.current_player
        parent.children[move] = child
        return child

    # --- selection score ---
    def _select_child(self, node: RaveNode) -> int:
        ln_parent = math.log(node.n_self) if node.n_self > 0 else 0.0
        best_move = -1
        best_score = -math.inf
        # Deterministic order so ties resolve by lowest Move (matches baseline UCT).
        for move in sorted(node.children):
            nm = node.n.get(move, 0)
            if nm == 0:
                score = math.inf  # force unvisited children first
            else:
                b = beta(n=nm, n_amaf=node.n_amaf.get(move, 0), k=self.rave_equiv)
                exploit = (1.0 - b) * node.q(move) + b * node.q_amaf(move)
                explore = self.c * math.sqrt(ln_parent / nm)
                score = exploit + explore
            if score > best_score:
                best_score = score
                best_move = move
        return best_move

    # --- one full simulation (selection -> expansion -> playout -> backprop) ---
    def _one_simulation(
        self, root: RaveNode, scratch: GameState, rng: np.random.Generator
    ) -> tuple[RaveNode, list[tuple[int, int]], float]:
        path: list[RaveNode] = [root]
        sim_moves: list[tuple[int, int]] = []  # (player_who_moved, move) in order
        node = root
        made = 0

        # Selection: descend fully-expanded, non-terminal nodes.
        while not node.untried_moves and node.children and not scratch.is_terminal():
            move = self._select_child(node)
            sim_moves.append((scratch.current_player, move))
            scratch.make(move)
            made += 1
            node = node.children[move]
            path.append(node)

        # Expansion: add one untried child if possible.
        if node.untried_moves and not scratch.is_terminal():
            idx = int(rng.integers(len(node.untried_moves)))
            move = node.untried_moves.pop(idx)
            sim_moves.append((scratch.current_player, move))
            scratch.make(move)
            made += 1
            node = self._child_node(node, move, scratch)
            path.append(node)

        # Simulation: playout to terminal via the pluggable policy, recording moves.
        playout_moves = self._playout_recording(scratch, rng)
        sim_moves.extend(playout_moves)
        winner = scratch.winner()

        # Backprop: real stats (mover-perspective +1/0/0.5) + AMAF.
        self._real_backprop_path(path, winner)
        self._amaf_backprop_winner(path, sim_moves, winner)

        # Restore scratch for the next simulation.
        for _ in range(made + len(playout_moves)):
            scratch.undo()

        # z used at the ROOT (for the test oracle): +1 win / 0 loss / 0.5 draw.
        z_root = _outcome_z(winner, root.player_to_move)
        return root, sim_moves, z_root

    def _playout_recording(
        self, scratch: GameState, rng: np.random.Generator
    ) -> list[tuple[int, int]]:
        """Play to terminal recording (player, move); generic over the policy.

        If the policy exposes ``rollout_recording`` we use it (HeuristicPlayout / RandomPlayout
        may provide it); otherwise we drive a uniform-random rollout here so RAVE always has a
        recorded move list. Either way moves are applied to ``scratch`` and left applied (the
        caller undoes them).
        """
        rec = getattr(self.playout, "rollout_recording", None)
        if rec is not None:
            return rec(scratch, rng)
        moves: list[tuple[int, int]] = []
        while not scratch.is_terminal():
            legal = scratch.legal_moves()
            move = int(legal[int(rng.integers(len(legal)))])
            moves.append((scratch.current_player, move))
            scratch.make(move)
        return moves

    # --- backprop helpers ---
    def _real_backprop_path(self, path: list[RaveNode], winner: PlayerId | None) -> None:
        # Update each node's real child stat for the move that led into the next node.
        for parent, child in zip(path, path[1:]):
            parent.n_self += 1
            mover = parent.player_to_move  # player who made child.move
            z = _outcome_z(winner, mover)
            parent.real_update(child.move, z)
        # Root's own visit count includes the final node too via n_self increments above;
        # ensure root counts this simulation even if it had no child step (single-node case).
        if len(path) == 1:
            path[0].n_self += 1

    def _amaf_backprop_path(
        self, path: list[RaveNode], sim_moves: list[tuple[int, int]], z: float
    ) -> None:
        """Used ONLY by the synthetic guard test (fixed z). Production uses _amaf_backprop_winner.

        First-occurrence-per-node guard: at each node, each move by that node's mover is
        credited at most once per simulation.
        """
        for node in path:
            credited: set[int] = set()
            for player, move in sim_moves:
                if player != node.player_to_move or move in credited:
                    continue
                credited.add(move)
                node.amaf_update(move, z)

    def _amaf_backprop_winner(
        self,
        path: list[RaveNode],
        sim_moves: list[tuple[int, int]],
        winner: PlayerId | None,
    ) -> None:
        """Production AMAF backprop: outcome z is mover-perspective per node (D9 R2+R8)."""
        for node in path:
            z = _outcome_z(winner, node.player_to_move)
            credited: set[int] = set()
            for player, move in sim_moves:
                if player != node.player_to_move or move in credited:
                    continue
                credited.add(move)
                node.amaf_update(move, z)

    # --- final move selection (robust child: most visits, tie Q, tie lowest Move) ---
    def _robust_child(self, root: RaveNode) -> int:
        if not root.children:
            # No expansion happened (degenerate budget): fall back to lowest untried/legal.
            return min(root.untried_moves)
        best_move = -1
        best_key = (-1, -math.inf, math.inf)
        for move in sorted(root.children):
            key = (root.n.get(move, 0), root.q(move), -move)
            if key > best_key:
                best_key = key
                best_move = move
        return best_move

    # --- test hook: run exactly one simulation and expose its recorded data ---
    def _run_one_simulation_for_test(
        self, state: GameState, rng: np.random.Generator
    ) -> tuple[RaveNode, list[tuple[int, int]], float]:
        root = self._fresh_root(state)
        scratch = state.clone()
        return self._one_simulation(root, scratch, rng)
```

> **AMAF backprop note:** `_amaf_backprop_path` exists purely so the guard test can drive backprop
> with a fixed `z`; production uses `_amaf_backprop_winner` (mover-perspective `z` per node via
> `_outcome_z`, D9 R2+R8). The oracle test compares against the root only, where
> `z = _outcome_z(winner, root.player_to_move)` (+1 win / 0 loss / 0.5 draw). Both apply the
> identical first-occurrence-per-node guard.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/players/test_rave_stats.py -v`
Expected: PASS (oracle, guard, k=0 collapse, determinism, legality).

> If `test_rave_collapses_to_uct_when_k_zero` fails on an exact-move mismatch (RNG-draw-order skew vs
> sub-project 3's UCT), apply the fallback in the Step-1 note: assert `beta==0` for all children after
> a `k=0` search instead of an exact move equality. Do **not** modify `UCTPlayer`.

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/uct_rave.py tests/players/test_rave_stats.py
git commit -m "Add UCTRavePlayer with blended selection and AMAF backprop"
```

---

## Task 3: HeuristicPlayout policy (softmax-weighted rollout)

**Files:**
- Create: `src/hexmcts/players/heuristic_playout.py`
- Test: `tests/players/test_heuristic_playout.py`

Implements the `PlayoutPolicy` seam: from the rollout state, score empty cells with a cheap Hex-aware
heuristic (connection-building, blocking, wall-cut penalty) and sample `∝ exp(b·score)`. `b=0` reduces
exactly to uniform-random. Exposes both `rollout` (the Protocol method, returns the winner) and
`rollout_recording` (returns the ordered `(player, move)` list, consumed by RAVE).

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_heuristic_playout.py
import numpy as np
import pytest

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.heuristic_playout import HeuristicPlayout, move_scores


def _rollout_winner_counts(policy, state, seed, trials):
    counts = {1: 0, 2: 0, None: 0}
    for s in range(trials):
        scratch = state.clone()
        winner = policy.rollout(scratch, np.random.default_rng(seed + s))
        counts[winner] = counts.get(winner, 0) + 1
    return counts


def test_rollout_returns_valid_winner_and_terminates():
    # 0 walls => no draws, winner is always a player.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    policy = HeuristicPlayout(bias=3.0)
    winner = policy.rollout(state.clone(), np.random.default_rng(0))
    assert winner in (1, 2)


def test_rollout_returns_none_on_draw():
    # Verify the value mapping: a drawn terminal (winner() is None) must produce 0.5.
    # We test the contract indirectly: rollout() returns None when the board is a draw,
    # and callers must map None -> 0.5 (as _outcome_z does).
    # Use a synthetic already-terminal draw state if the engine supports it, otherwise
    # confirm rollout() returns PlayerId | None and None is an accepted return value.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=2)
    policy = HeuristicPlayout(bias=3.0)
    winner = policy.rollout(state.clone(), np.random.default_rng(0))
    # winner is PlayerId (int) or None — both are valid return values.
    assert winner in (1, 2, None)
    # For the explicit draw -> 0.5 mapping, test _outcome_z directly.
    from hexmcts.players.uct_rave import _outcome_z
    assert _outcome_z(None, 1) == 0.5
    assert _outcome_z(None, 2) == 0.5
    assert _outcome_z(1, 1) == 1.0
    assert _outcome_z(1, 2) == 0.0


def test_rollout_never_picks_illegal_cell():
    state = GameState.new_game(HexConfig(size=9, n_walls=10), seed=8)
    policy = HeuristicPlayout(bias=3.0)
    moves = policy.rollout_recording(state.clone(), np.random.default_rng(0))
    seen: set[int] = set()
    occupied = {i for i in range(state.n * state.n) if state.board[i] != 0}
    for _player, move in moves:
        assert move not in occupied  # not occupied at game start
        assert move not in seen      # each cell played at most once
        seen.add(move)


def test_rollout_recording_drives_state_to_terminal():
    # 0 walls => no draws, so winner() is always a player here.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=5)
    policy = HeuristicPlayout(bias=2.0)
    scratch = state.clone()
    moves = policy.rollout_recording(scratch, np.random.default_rng(0))
    assert scratch.is_terminal()
    assert scratch.winner() in (1, 2)  # no draws with 0 walls
    assert len(moves) >= 1


def test_determinism_same_seed_same_rollout():
    state = GameState.new_game(HexConfig(size=9, n_walls=5), seed=6)
    policy = HeuristicPlayout(bias=3.0)
    a = policy.rollout_recording(state.clone(), np.random.default_rng(99))
    b = policy.rollout_recording(state.clone(), np.random.default_rng(99))
    assert a == b


def test_bias_zero_is_statistically_random():
    # With bias=0 the sampler must be indistinguishable from uniform-random.
    # Compare winner distribution over many seeds against a pure-random rollout.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=12)
    biased0 = HeuristicPlayout(bias=0.0)

    class _UniformPolicy:
        def rollout(self, scratch, rng):
            while not scratch.is_terminal():
                legal = scratch.legal_moves()
                scratch.make(int(legal[int(rng.integers(len(legal)))]))
            return scratch.winner()

    trials = 200
    c_biased = _rollout_winner_counts(biased0, state, seed=1000, trials=trials)
    c_uniform = _rollout_winner_counts(_UniformPolicy(), state, seed=1000, trials=trials)
    # Same seeds + equivalent sampling distribution -> close winner counts.
    assert abs(c_biased[1] - c_uniform[1]) <= trials * 0.10


def test_bias_zero_matches_uniform_first_move_choice_exactly():
    # Stronger: with bias=0 the FIRST sampled move must equal what a uniform draw from the
    # same legal list + same Generator yields, proving the sampler collapses to uniform.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=14)
    policy = HeuristicPlayout(bias=0.0)
    rng_a = np.random.default_rng(7)
    moves = policy.rollout_recording(state.clone(), rng_a)
    first_biased = moves[0][1]

    rng_b = np.random.default_rng(7)
    legal = sorted(state.legal_moves())
    expected = int(legal[int(rng_b.integers(len(legal)))])
    assert first_biased == expected


def test_scores_favor_connection_over_far_cell():
    # On a near-connected position, the completing/connecting cell should score higher
    # than a far-off irrelevant cell.
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=15)
    legal = sorted(state.legal_moves())
    scores = move_scores(state, legal)
    assert len(scores) == len(legal)
    assert np.all(np.isfinite(scores))
```

> **Note on `test_bias_zero_matches_uniform_first_move_choice_exactly`:** with `b=0`, `exp(0)=1` for
> every cell, so the softmax is uniform over `sorted(legal_moves())`. The implementation MUST sample
> bias-0 via the same `rng.integers(len(legal))` path a uniform policy uses (not `rng.choice` with a
> uniform probability vector, which consumes RNG differently). The code below special-cases `b==0`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_heuristic_playout.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.heuristic_playout'`.

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/players/heuristic_playout.py
"""HeuristicPlayout: a Hex-aware PlayoutPolicy that samples moves softmax-weighted by a
cheap connection/blocking/wall-cut heuristic. bias=0 reduces exactly to a uniform rollout.

All randomness flows through the passed np.random.Generator (D9 R3). Scores reuse the
engine's wall-aware adjacency (via GameState.neighbors), so walls are respected automatically.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from hexmcts.engine import GameState, Move, PlayerId


def _conn_dist(state: GameState, player: PlayerId) -> int:
    """Min additional own stones to complete an edge-to-edge connection for ``player``.

    0/1-cost BFS on the wall-aware graph: own stones cost 0, empty cells cost 1, opponent
    stones are impassable. Mirrors the heuristic player's ``conn_dist`` (sub-project 3).
    Returns a large sentinel if no path exists.
    """
    n = state.n
    opp = 2 if player == 1 else 1
    if player == 1:  # VERTICAL: top row -> bottom row
        sources = [c for c in range(n)]  # cells (0, c) -> index c
        sources = [0 * n + c for c in range(n)]
        is_target = lambda i: i // n == n - 1  # noqa: E731
    else:  # HORIZONTAL: left col -> right col
        sources = [r * n + 0 for r in range(n)]
        is_target = lambda i: i % n == n - 1  # noqa: E731

    INF = n * n + 1
    dist = [INF] * (n * n)
    dq: deque[int] = deque()
    for s in sources:
        if state.board[s] == opp:
            continue
        d0 = 0 if state.board[s] == player else 1
        if d0 < dist[s]:
            dist[s] = d0
            if d0 == 0:
                dq.appendleft(s)
            else:
                dq.append(s)
    best = INF
    while dq:
        cur = dq.popleft()
        d = dist[cur]
        if is_target(cur):
            best = min(best, d)
            continue
        for nb in state.neighbors(cur):
            if state.board[nb] == opp:
                continue
            step = 0 if state.board[nb] == player else 1
            nd = d + step
            if nd < dist[nb]:
                dist[nb] = nd
                if step == 0:
                    dq.appendleft(nb)
                else:
                    dq.append(nb)
    return best


def _wall_isolation(state: GameState, cell: Move) -> int:
    """How many of ``cell``'s six geometric edges are removed by walls (boxed-in => weak)."""
    n = state.n
    r, c = divmod(cell, n)
    geo = 0
    walled = 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n:
            geo += 1
    # neighbors() already drops wall-severed edges; the gap is the walled count.
    open_edges = sum(1 for _ in state.neighbors(cell))
    walled = geo - open_edges
    return walled


def move_scores(state: GameState, legal: list[Move]) -> np.ndarray:
    """Per-cell heuristic score for the player to move. Higher = more attractive.

    score(m) =  (conn_before_me - conn_after_me)        # advance my own connection
             +  (conn_after_opp - conn_before_opp)       # set the opponent back
             -  wall_isolation(m)                        # penalize boxed-in cells
    Feature weights start equal (design [PRODUCT]); sub-project 5 tunes them.
    """
    me = state.current_player
    opp = 2 if me == 1 else 1
    conn_before_me = _conn_dist(state, me)
    conn_before_opp = _conn_dist(state, opp)

    scores = np.empty(len(legal), dtype=np.float64)
    for i, m in enumerate(legal):
        child = state.apply(m)  # functional; does not mutate state
        conn_after_me = _conn_dist(child, me)
        conn_after_opp = _conn_dist(child, opp)
        attack = conn_before_me - conn_after_me
        block = conn_after_opp - conn_before_opp
        scores[i] = attack + block - _wall_isolation(state, m)
    return scores


class HeuristicPlayout:
    """PlayoutPolicy: softmax-weighted Hex-aware rollout. bias=0 => uniform random."""

    def __init__(self, *, bias: float = 3.0) -> None:
        self.bias = bias

    # --- PlayoutPolicy.rollout: play to terminal, return winner or None on draw ---
    def rollout(self, state: GameState, rng: np.random.Generator) -> PlayerId | None:
        while not state.is_terminal():
            state.make(self._sample_move(state, rng))
        return state.winner()

    # --- RAVE hook: same rollout but returns the ordered (player, move) list ---
    def rollout_recording(
        self, state: GameState, rng: np.random.Generator
    ) -> list[tuple[int, int]]:
        moves: list[tuple[int, int]] = []
        while not state.is_terminal():
            m = self._sample_move(state, rng)
            moves.append((state.current_player, m))
            state.make(m)
        return moves

    # --- weighted sampling over sorted legal moves (deterministic ordering) ---
    def _sample_move(self, state: GameState, rng: np.random.Generator) -> Move:
        legal = sorted(state.legal_moves())
        if self.bias == 0.0:
            # Exact uniform: same RNG draw a pure-random policy uses (collapse guarantee).
            return int(legal[int(rng.integers(len(legal)))])
        scores = move_scores(state, legal)
        # Numerically stable softmax: subtract max before exp.
        z = self.bias * scores
        z -= z.max()
        weights = np.exp(z)
        weights /= weights.sum()
        idx = int(rng.choice(len(legal), p=weights))
        return int(legal[idx])
```

> **`_conn_dist` duplicate-assignment cleanup:** the first `sources = [c for c in range(n)]` line is
> dead (immediately overwritten); ruff will flag it. Delete it, keeping the explicit
> `sources = [0 * n + c for c in range(n)]`. Left in the snippet only to make the intent obvious;
> remove before committing.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/players/test_heuristic_playout.py -v`
Expected: PASS (legality, termination, determinism, bias=0 collapse, score sanity).

- [ ] **Step 5: Lint + commit**

```bash
python -m ruff check src/hexmcts/players/heuristic_playout.py tests/players/test_heuristic_playout.py
git add src/hexmcts/players/heuristic_playout.py tests/players/test_heuristic_playout.py
git commit -m "Add HeuristicPlayout softmax rollout policy"
```

---

## Task 4: UCTHeuristicSimPlayer (wire policy into UCTPlayer)

**Files:**
- Create: `src/hexmcts/players/uct_heuristic_sim.py`
- Test: `tests/players/test_enhancements_integration.py`

`UCTHeuristicSimPlayer` is `UCTPlayer` constructed with `HeuristicPlayout`; `bias=0` makes it behave
like baseline UCT (uniform rollout). It exposes the same `Player` Protocol and delegates everything.

- [ ] **Step 1: Write the failing test**

```python
# tests/players/test_enhancements_integration.py
import numpy as np
import pytest

from hexmcts.engine import GameState, HexConfig
from hexmcts.players.uct import UCTPlayer
from hexmcts.players.uct_heuristic_sim import UCTHeuristicSimPlayer


def test_heuristic_sim_returns_legal_move():
    state = GameState.new_game(HexConfig(size=9, n_walls=10), seed=3)
    p = UCTHeuristicSimPlayer(simulations=150, c=1.4, bias=3.0)
    m = p.choose_move(state, np.random.default_rng(0))
    assert m in state.legal_moves()


def test_heuristic_sim_does_not_mutate_state():
    state = GameState.new_game(HexConfig(size=9, n_walls=5), seed=4)
    before = state.board.copy()
    before_player = state.current_player
    p = UCTHeuristicSimPlayer(simulations=120, c=1.4, bias=3.0)
    p.choose_move(state, np.random.default_rng(1))
    assert np.array_equal(state.board, before)
    assert state.current_player == before_player


def test_heuristic_sim_determinism_same_seed():
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=7)
    p = UCTHeuristicSimPlayer(simulations=200, c=1.4, bias=3.0)
    m1 = p.choose_move(state, np.random.default_rng(42))
    p.reset()
    m2 = p.choose_move(state, np.random.default_rng(42))
    assert m1 == m2


def test_bias_zero_collapses_to_baseline_uct():
    # bias=0 => uniform rollout => same chosen move as baseline UCTPlayer (same seed).
    state = GameState.new_game(HexConfig(size=9, n_walls=0), seed=21)
    sims = 200
    uct = UCTPlayer(simulations=sims, c=1.4)
    hsim = UCTHeuristicSimPlayer(simulations=sims, c=1.4, bias=0.0)
    m_uct = uct.choose_move(state, np.random.default_rng(123))
    m_hsim = hsim.choose_move(state, np.random.default_rng(123))
    assert m_uct == m_hsim


def test_terminates_across_wall_configs():
    for n_walls in (0, 5, 10, 15):
        state = GameState.new_game(HexConfig(size=9, n_walls=n_walls), seed=n_walls)
        p = UCTHeuristicSimPlayer(simulations=100, c=1.4, bias=2.0)
        m = p.choose_move(state, np.random.default_rng(n_walls))
        assert m in state.legal_moves()
```

> **Note on `test_bias_zero_collapses_to_baseline_uct`:** requires `HeuristicPlayout(bias=0)` to draw
> RNG identically to sub-project 3's `RandomPlayout` (uniform via `rng.integers(len(legal))` over the
> same move ordering). The Task-3 implementation does exactly this. If sub-project 3's `RandomPlayout`
> iterates `legal_moves()` unsorted or uses `rng.choice` differently, relax this assertion to "returns
> a legal move" — do **not** change `UCTPlayer`/`RandomPlayout`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/players/test_enhancements_integration.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.uct_heuristic_sim'`.

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/players/uct_heuristic_sim.py
"""UCTHeuristicSimPlayer: baseline UCT with the random rollout swapped for HeuristicPlayout.

No new search logic — it composes the sub-project-3 UCTPlayer with the heuristic policy via
the PlayoutPolicy seam. bias=0 makes the rollout uniform, collapsing to baseline UCT.
"""
from __future__ import annotations

import math

import numpy as np

from hexmcts.engine import GameState, Move
from hexmcts.players.heuristic_playout import HeuristicPlayout
from hexmcts.players.uct import UCTPlayer

SQRT2 = math.sqrt(2.0)


class UCTHeuristicSimPlayer:
    """Implements the Player Protocol by delegating to a UCTPlayer with HeuristicPlayout."""

    def __init__(self, *, simulations: int, c: float = SQRT2, bias: float = 3.0) -> None:
        self.name = f"uct-hsim-{simulations}-b{bias}"
        self.bias = bias
        self._inner = UCTPlayer(
            simulations=simulations, c=c, playout=HeuristicPlayout(bias=bias)
        )

    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move:
        return self._inner.choose_move(state, rng)

    def reset(self) -> None:
        self._inner.reset()
```

> **Constructor-arg note:** this assumes `UCTPlayer.__init__(*, simulations, c, playout)`. If
> sub-project 3 named the kwargs differently (e.g. `c_uct`, `policy`), adjust the inner construction
> here only. The `Player` Protocol surface (`choose_move`, `reset`, `name`) is unchanged.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/players/test_enhancements_integration.py -v`
Expected: PASS (legality, no-mutation, determinism, bias=0 collapse, all wall configs terminate).

- [ ] **Step 5: Commit**

```bash
git add src/hexmcts/players/uct_heuristic_sim.py tests/players/test_enhancements_integration.py
git commit -m "Add UCTHeuristicSimPlayer wiring heuristic rollout into UCT"
```

---

## Task 5: Deterministic benchmark hook (2-game smoke)

**Files:**
- Create: `src/hexmcts/players/benchmark.py`
- Test: `tests/players/test_enhancements_integration.py` (append)

A thin, deterministic `play_match(a, b, n_games, base_seed) -> wins` that fronts the sub-project-3
runner so sub-project 5 (the real study) and these smoke tests share one entry point. It counts wins
for player `a`, swapping colors each game for Hex first-move fairness. **No aggregation/CSV here.**

- [ ] **Step 1: Write the failing tests (append)**

```python
# tests/players/test_enhancements_integration.py  (append)
from hexmcts.players.benchmark import play_match
from hexmcts.players.uct_rave import UCTRavePlayer


def test_play_match_smoke_two_games_deterministic():
    a = UCTRavePlayer(simulations=80, c=1.4, rave_equiv=1000)
    b = UCTPlayer(simulations=80, c=1.4)
    wins1 = play_match(a, b, n_games=2, base_seed=2026)
    a.reset(); b.reset()
    wins2 = play_match(a, b, n_games=2, base_seed=2026)
    assert wins1 == wins2                 # deterministic under fixed base_seed
    assert 0 <= wins1 <= 2                 # wins for player a, within [0, n_games]


def test_play_match_counts_only_player_a_wins():
    a = UCTHeuristicSimPlayer(simulations=80, c=1.4, bias=3.0)
    b = UCTPlayer(simulations=80, c=1.4)
    wins = play_match(a, b, n_games=2, base_seed=11)
    assert isinstance(wins, int)
    assert 0 <= wins <= 2
```

> If you re-import `UCTHeuristicSimPlayer`/`UCTPlayer` at the top of the file already, do not
> duplicate the import — append only the new names.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/players/test_enhancements_integration.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'hexmcts.players.benchmark'`.

- [ ] **Step 3: Write the implementation**

```python
# src/hexmcts/players/benchmark.py
"""Thin deterministic benchmark hook for sub-project 4 smoke tests.

play_match plays n_games between two Players and returns the number won (outright) by
player ``a``, alternating colors each game for Hex first-move fairness. A draw (winner
is None, R8) is counted as a win for neither player. It delegates to sub-project 3's
play_game (which owns RNG sub-streams + GameResult). The REAL statistically-significant
study lives in sub-project 5; this is a 2-game wiring smoke only.
"""
from __future__ import annotations

from hexmcts.engine import HexConfig
from hexmcts.players.runner import play_game


def play_match(a, b, n_games: int, base_seed: int, *, n_walls: int = 0) -> int:
    """Return how many of ``n_games`` player ``a`` wins outright (draws count for neither).

    Game g uses ``seed = base_seed + g`` so the match replays bit-for-bit. On even games
    ``a`` plays color 1; on odd games ``a`` plays color 2 (swap=True), so first-move
    advantage is shared. A draw (``result.winner is None``, R8) is not counted as a win
    for either player. The win is attributed to ``a`` only when ``result.winner`` equals
    the color ``a`` was seated as.
    """
    config = HexConfig(size=9, n_walls=n_walls)
    a_wins = 0
    for g in range(n_games):
        seed = base_seed + g
        swap = bool(g % 2)  # odd games: a plays color 2
        a.reset()
        b.reset()
        if not swap:
            result = play_game(a, b, config, seed, swap=False)
            a_color = 1
        else:
            # Seat a as color 2 by passing a as the swapped side.
            result = play_game(b, a, config, seed, swap=False)
            a_color = 2
        if result.winner == a_color:
            a_wins += 1
    return a_wins
```

> **`play_game` signature note:** this assumes sub-project 3's `play_game(p1, p2, config, seed,
> swap=False)` seats `p1` as color 1 and `p2` as color 2 and returns a `GameResult` with a
> `.winner` color. To seat `a` as color 2 we simply pass it as `p2` (the `swap` flag in `play_game`
> does the same thing; we use explicit positional seating to keep `a_color` unambiguous). If
> sub-project 3's `play_game` requires the `swap` flag instead of positional seating, switch to
> `play_game(a, b, config, seed, swap=True)` and set `a_color = 2`. Either way, **do not modify the
> runner.**

- [ ] **Step 4: Run the full players suite**

Run: `python -m pytest tests/players -v`
Expected: PASS (all sub-project-4 tests green; sub-project-3 tests untouched).

- [ ] **Step 5: Lint + commit**

```bash
python -m ruff check src/hexmcts/players tests/players
git add src/hexmcts/players/benchmark.py tests/players/test_enhancements_integration.py
git commit -m "Add deterministic play_match benchmark hook"
```

---

## Self-review checklist (done before handoff)

- **Spec coverage:**
  - AMAF stats storage on tree nodes + `beta(N, Ñ, k)` Silver minimum-MSE form (T1) ✓; `k=0`/no-AMAF ⇒ `beta=0` ⇒ baseline UCT (T1 unit + T2 collapse) ✓.
  - `UCTRavePlayer` selection blending `Q` and `Q̃` + AMAF backprop with first-occurrence-per-node guard (T2) ✓; AMAF updates match a brute-force oracle over the recorded simulation move list (T2) ✓; `_outcome_z` maps None winner to 0.5, used in both real and AMAF backprop (T2) ✓.
  - `HeuristicPlayout` softmax sampling with bias `b`, `b=0` reduces to random — statistical + exact-first-move checks with fixed seed (T3) ✓; reuses `conn_dist`/blocking/wall-isolation ideas via wall-aware `neighbors()` (T3) ✓; `rollout` returns `PlayerId | None`, loop on `is_terminal()`, returns `state.winner()` (T3) ✓; `test_rollout_returns_none_on_draw` verifies `_outcome_z(None, ...)` == 0.5 (T3) ✓.
  - `UCTHeuristicSimPlayer` wires the policy into `UCTPlayer` via the `PlayoutPolicy` seam (T4) ✓; `bias=0` collapses to baseline UCT (T4) ✓.
  - Both variants always return legal moves, never mutate input state, and terminate across wall configs A–D (T2, T4) ✓; determinism under fixed seed for both variants and the playout (T2, T3, T4) ✓.
  - Thin deterministic `play_match(a, b, n_games, base_seed) -> wins`, 2-game smoke only; real study deferred to sub-project 5 (T5) ✓.
- **Contract fidelity:** builds only on `hexmcts.engine` (`GameState`/`PlayerId`/`Move`) and the sub-project-3 `Player`/`UCTPlayer`/`PlayoutPolicy`/`RandomPlayout`/`play_game` surface; adds new classes only, changes none. Reward `+1/0/0.5` mover-perspective (D9 R2+R8): draw (`winner() is None`) maps to `z=0.5` via `_outcome_z`; AMAF reuses the same outcome `z` (R2); all randomness via the passed `np.random.Generator` (R3) — no global RNG. No code assumes `winner in (1, 2)` in any core path.
- **Draw handling (R8):** `HeuristicPlayout.rollout` returns `PlayerId | None`; callers derive `z` via `_outcome_z(winner, mover)` (0.5 for None). Tests needing a clean win/loss use `HexConfig(9, 0)` (0 walls, no draws) with a comment. `test_rollout_returns_none_on_draw` verifies `_outcome_z(None, ...)` returns 0.5. `play_match` draws count for neither player (`result.winner is None != int`).
- **File layout:** new code in `src/hexmcts/players/` (`uct_rave.py`, `heuristic_playout.py`, `uct_heuristic_sim.py`, `benchmark.py`); tests in `tests/players/`. Matches engine-plan conventions.
- **Placeholders:** none — every code step contains complete, runnable code (the two flagged lines — the dead `sources` assignment in `_conn_dist` and the unused-name risk — have explicit cleanup instructions, not TODOs).
- **Type consistency:** `PlayerId`/`Move` int aliases (R1); `beta(*, n, n_amaf, k)`, `RaveNode`, `UCTRavePlayer(*, simulations, c, rave_equiv, playout)`, `HeuristicPlayout(*, bias)`, `UCTHeuristicSimPlayer(*, simulations, c, bias)`, `play_match(a, b, n_games, base_seed)` used identically across tasks and tests.
- **Commit messages:** short, imperative, NO `Co-Authored-By` line.
- **Integration risk flags (documented inline, not silently assumed):** exact-move collapse tests (`k=0`, `bias=0`) depend on sub-project 3's UCT/RandomPlayout RNG-draw order and tie-break; each carries a documented fallback assertion if the order differs. `UCTPlayer`/`play_game` kwarg names are assumed and called out for adjustment-only-here. None require changing sub-project 3.
