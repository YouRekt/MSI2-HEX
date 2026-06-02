# Sub-project 3 — MCTS Framework + Baseline Players + AI-vs-AI Runner

Date: 2026-06-02
Status: Accepted (PM may veto)
Depends on: [architecture decisions](2026-06-02-architecture-decisions.md), [engine design](2026-06-02-hex-game-engine-design.md)

## Purpose

Define the **Player interface** that sub-projects 4 (RAVE / heuristic simulations) and 5
(experiment harness) consume verbatim, and ship the first three players that satisfy it:
a baseline **UCT** MCTS player, a no-MCTS **rule-based heuristic** opponent, and a **random**
player for sanity tests. Also provide an **AI-vs-AI match runner** that plays one Player
against another from a seed and returns a structured result record. This sub-project owns no
game rules — it consumes the engine's `GameState` and nothing else.

## Public API — the Player contract (consumed verbatim by sub-projects 4 & 5)

```python
from typing import Protocol
import numpy as np
from hexmcts.engine import GameState, Move

class Player(Protocol):
    name: str                       # stable identifier for logging/result records
    def choose_move(self, state: GameState, rng: np.random.Generator) -> Move: ...
    def reset(self) -> None: ...    # clear per-game internal state (tree, caches) between games
```

Contract rules (enforced by tests, relied on by #4/#5):

- `choose_move` MUST return a `Move` with `move ∈ state.legal_moves()`; it MUST NOT
  mutate the `state` it is handed (it may `clone()` and `make/undo` on the copy).
- **All randomness MUST flow through the passed `rng`** (an `np.random.Generator`). A Player
  holds no internal RNG and never touches the global NumPy/`random` state (D6). The runner
  owns the generator and derives a per-player stream so a game replays bit-for-bit.
- `reset()` returns the Player to a fresh-game state. The same Player object may play many
  games (the runner calls `reset()` before each); a stateless player (`Random`, `Heuristic`)
  implements it as a no-op, `UCTPlayer` drops any retained tree/stats.
- `name` is a human/CSV-friendly label (e.g. `"uct-2000"`, `"heuristic"`, `"random"`).

This is the *entire* surface #4 and #5 build on. New players (RAVE, heuristic-sim UCT) are
just new classes implementing this Protocol — no interface change.

## UCTPlayer — baseline MCTS

Classic four-phase UCT over a per-move search tree, rebuilt each `choose_move` call.

```python
class UCTPlayer:                    # implements Player
    name: str
    def __init__(self, *, simulations: int, c: float = SQRT2,
                 playout: PlayoutPolicy = RandomPlayout()): ...
```

**Phases (per `choose_move`):**

1. **Selection** — from the root, descend fully-expanded nodes choosing the child maximizing
   UCT:  `Q_i / N_i + c * sqrt(ln(N_parent) / N_i)`  (Q from the *mover-at-that-node*'s
   perspective so backprop signs stay consistent).
2. **Expansion** — add one unexpanded legal child of the selected leaf.
3. **Simulation** — run the pluggable `playout` policy from the expanded node to a terminal
   state; default = uniform-random legal moves drawn from `rng`.
4. **Backpropagation** — propagate the terminal `winner()` up the path, incrementing `N` and
   adding `+1/0` (or `+1/-1`) to `Q` per node according to which player moved into it.

After the budget is spent, pick the **most-visited** root child (robust child), not the
highest-Q — standard and less variance-prone. Ties broken by Q, then by lowest `Move` for
determinism.

**Hot loop / engine usage:** the player `clone()`s the root state once, then walks the tree
using `make(move)` / `undo()` on that single clone — no per-node `GameState` allocation
(engine design lines 43–51). The DSU rollback in `undo` keeps win checks O(α). A node stores
only `{move, N, Q, children, untried_moves}` (ints/arrays), not a `GameState`.

**Budget:** `simulations` = simulations-per-move (PRODUCT default below). The spec compares
500 vs 2000 sims/move; both are plain constructor args so the harness sweeps them.

**Per-move timing:** `choose_move` records wall-clock (`time.perf_counter`) for the call and
the actual simulation count run; the runner reads these per move (see result record).

### Pluggable playout policy — the seam for sub-project 4

```python
class PlayoutPolicy(Protocol):
    def rollout(self, state: GameState, rng: np.random.Generator) -> Player: ...
        # plays state to terminal (on a clone via make/undo), returns the winner

class RandomPlayout:    # this sub-project's default
    def rollout(self, state, rng) -> Player: ...
```

`UCTPlayer` calls `self.playout.rollout(...)` in the simulation phase and knows nothing else
about it. **Sub-project 4 slots in by providing new `PlayoutPolicy` implementations**
(heuristic-weighted rollout) or a RAVE-aware selection variant — no change to `UCTPlayer`'s
phase structure or to the `Player` interface. The seam is the `playout` constructor arg + the
`PlayoutPolicy` Protocol. (RAVE additionally augments node stats; it subclasses/wraps
`UCTPlayer` rather than altering this contract — explicitly **out of scope here**.)

## HeuristicPlayer — rule-based baseline opponent (no MCTS)

Picks the legal move maximizing a hand-weighted score; deterministic given the state, with
`rng` used only to break exact ties (keeps determinism + avoids first-index bias).

**Core metric — wall-aware "two-distance" / shortest connection length.** On the engine's
wall-aware adjacency graph, compute, for the player to move, the minimum number of *additional*
own stones needed to complete an edge-to-edge connection (a BFS where own stones cost 0, empty
cells cost 1, opponent stones / wall-severed edges are impassable). This `conn_dist(player)` is
the standard, cheap, genuinely-Hex evaluation; smaller is better.

**Score of a candidate move `m`** (apply `m` on a clone, then):

```
score(m) =  w_attack * (conn_dist_before(me)  - conn_dist_after(me))      # do I get closer?
          + w_block  * (conn_dist_after(opp)  - conn_dist_before(opp))    # do I set opp back?
          - w_wallcut* wall_isolation(m)        # penalize cells whose useful edges are walled
          + w_center * central_bonus(m, move_number)   # early-game center preference, decays
```

- `conn_dist_*` use the same wall-aware graph as win detection (no geometry duplicated).
- `wall_isolation(m)` = count of `m`'s six axis-edges removed by walls (cells boxed in by
  walls are weak); pushes the player to "avoid wall-cut regions".
- `central_bonus` is a precomputed distance-to-center table, multiplied by a factor that
  decays to ~0 after the opening so it only biases early moves.
- Two BFS evaluations per candidate (me, opp) on a 9×9 graph is cheap enough to score every
  legal move each turn; if profiling complains, evaluate only the top-k by central_bonus.

The four weights are **PRODUCT tunables** (below). The player is intentionally simple but
plays real Hex: it shortens its own connection while lengthening the opponent's. It is the
baseline UCT must beat after beating Random.

## RandomPlayer

`choose_move` returns a uniform random element of `state.legal_moves()` drawn from `rng`.
`reset()` is a no-op. Used for engine/MCTS sanity tests and as the trivial opponent UCT must
dominate.

## AI-vs-AI match runner

```python
@dataclass(frozen=True)
class MoveRecord:
    ply: int            # 0-based move index in the game
    player: Player_     # 1 or 2 (who moved)
    move: Move
    seconds: float      # wall-clock for that choose_move call
    simulations: int    # sims actually run (0 for Random/Heuristic)

@dataclass(frozen=True)
class GameResult:
    winner: Player_                 # 1 or 2 (Hex never draws — D4)
    n_moves: int
    moves: list[MoveRecord]
    seed: int                       # game seed → full bit-for-bit replay
    config: HexConfig               # board size + n_walls used
    p1_name: str                    # name of the Player that played color 1
    p2_name: str                    # name of the Player that played color 2
    swapped: bool                   # True if colors were swapped for this game
    total_seconds: float

def play_game(p1: Player, p2: Player, config: HexConfig, seed: int,
              swap: bool = False) -> GameResult: ...

def play_match(a: Player, b: Player, config: HexConfig, seeds: Iterable[int],
               swap_colors: bool = True) -> list[GameResult]: ...
```

- `play_game`: `state = GameState.new_game(config, seed)`; `reset()` both players; spawn a
  per-game `np.random.Generator` from `seed` (and a derived sub-stream per player so the two
  players' randomness doesn't interleave-depend). Loop: current player's `choose_move` →
  validate move is legal → `apply` → record `MoveRecord` → until `is_terminal()`. Return the
  filled `GameResult`. `swap=True` seats player `a` as color 2 instead of color 1 (Hex's
  first-move advantage demands color-swapping for fair comparison).
- `play_match`: runs each seed once (and, with `swap_colors`, once more with sides swapped) and
  returns the flat list of `GameResult`s. **No aggregation/CSV here** — that is sub-project 5's
  job; this returns clean structured records it can fold over.

## PRODUCT-level tunable assumptions

> Marked tunable so the PM / harness can override without a redesign.

- **`c` (UCT exploration)** default `sqrt(2) ≈ 1.414` (theoretical value for 0/1 rewards).
  Likely re-tuned empirically in sub-project 5.
- **Default sims-per-move** `1000` as a neutral middle; the headline experiment runs **500**
  and **2000** explicitly (spec). Always an explicit constructor arg.
- **Heuristic weights** starting point `w_attack=1.0, w_block=0.8, w_center=0.3,
  w_wallcut=0.5`, `central_bonus` decaying over the first ~`n` plies. To be tuned against UCT.
- **Robust-child** (most-visited) vs **max-Q** final move selection — defaulting to
  most-visited; swappable if experiments prefer otherwise.

## Edge cases & invariants (become tests)

- A Player never returns an illegal move; the runner asserts legality every ply.
- Players do not mutate the state passed to `choose_move` (verified by hashing/clone-compare
  before & after).
- **Determinism:** same players + same seed (+ same swap flag) ⇒ identical `GameResult`
  (same move list, same winner) — the per-game RNG is the only randomness source.
- Every game **terminates** with a winner ∈ {1,2} in ≤ `n*n` plies (no draws — D4); the runner
  caps at `n*n` moves as a safety assert.
- `reset()` makes a reused Player behave identically to a freshly constructed one across games.
- UCT honors its budget: exactly `simulations` rollouts per move (recorded in `MoveRecord`).
- Timing is recorded but **never asserted as a threshold** (machine-dependent), only logged.

## Testing strategy (TDD)

1. **Interface conformance:** each player satisfies the `Player` Protocol (pyright + a runtime
   `isinstance`-style structural check); `choose_move` returns a legal move; no state mutation.
2. **UCT decisively beats RANDOM:** play a match (both colors, several seeds); UCT wins a large
   majority (assert e.g. ≥ 90% with a modest budget) — the core sanity bar from D8.
3. **UCT vs HEURISTIC:** smoke games run and finish; UCT at 2000 sims should beat the heuristic
   more often than at 500 (sanity on the budget knob; loose threshold to avoid flakiness).
4. **Determinism:** identical `GameResult` across repeated `play_game` with the same seed for
   Random, Heuristic, and UCT players.
5. **Termination:** fuzz N seeded games (incl. boards with 0/5/10/15 walls) — all reach a
   terminal state with exactly one winner inside the ply cap.
6. **Pluggable-policy seam:** inject a trivial stub `PlayoutPolicy` (e.g. always returns
   player-1 wins) into `UCTPlayer` and assert it is actually invoked and steers backprop — this
   guards the exact seam sub-project 4 plugs into, so #4 lands without refactoring.
7. **Heuristic metric:** on a hand-built near-connected position, `conn_dist` decreases and the
   heuristic picks the completing/blocking move.
8. **Runner records:** `GameResult`/`MoveRecord` fields populated correctly; color-swap seats
   players on the intended sides.

## Out of scope (later sub-projects)

- **RAVE** and **heuristic-simulation playout policies** — sub-project 4 (they implement the
  `PlayoutPolicy` Protocol / wrap `UCTPlayer`; the seam is defined here, the strategies are not).
- **Config sweeps, CSV logging, aggregation, plots, win-rate statistics** — sub-project 5
  (this layer returns structured `GameResult`s only).
- **Engine internals** (board, walls, win detection) — sub-project 1.
- **UI / rendering** — sub-project 2.
