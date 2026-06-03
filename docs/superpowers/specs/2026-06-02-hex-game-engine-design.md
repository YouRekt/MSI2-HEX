# Sub-project 1 — Hex Game Engine Design

Date: 2026-06-02
Status: Accepted (PM may veto)
Depends on: [architecture decisions](2026-06-02-architecture-decisions.md)

## Purpose

The foundational, dependency-free core: represent a 9×9 Hex board with random immutable
walls, enforce the rules, detect a winner, and do it fast enough for millions of MCTS
simulations. Every other sub-project consumes this and nothing else for game logic.

## Public API (the contract sub-projects 3–5 depend on)

```python
Player = int            # 1 = VERTICAL (top↔bottom), 2 = HORIZONTAL (left↔right)
Move   = int            # flattened cell index r*n + c (compact, hashable, fast)

class HexConfig:
    size: int = 9
    n_walls: int = 0

class Walls:
    """Immutable set of blocked edges (unordered cell-pairs). Built once per game."""
    def blocks(self, a: Move, b: Move) -> bool: ...

class GameState:
    n: int
    current_player: Player
    walls: Walls

    @classmethod
    def new_game(cls, config: HexConfig, seed: int) -> "GameState": ...

    def legal_moves(self) -> list[Move]:        # all empty cells
    def apply(self, move: Move) -> "GameState":  # returns new state (functional)
    def clone(self) -> "GameState":              # fast copy for search
    def is_terminal(self) -> bool:               # a win OR a full board
    def winner(self) -> PlayerId | None:         # None while undecided OR on a draw
    def is_draw(self) -> bool:                   # full board, no winner (walls only)
    def neighbors(self, cell: Move) -> Iterator[Move]:  # wall-aware adjacency
```

For MCTS performance we also expose an in-place fast path used inside the search tree:

```python
    def make(self, move: Move) -> None:   # mutate in place, pushes undo info
    def undo(self) -> None:               # pop last move
```

Players that want pure semantics use `apply`; the search hot loop uses `make/undo` on a
single cloned state to avoid per-node allocation. Both share the same win logic.

## Internal structures

- `board`: `np.ndarray` shape `(n, n)`, dtype `int8`, values `{0 empty, 1, 2}`.
- **Neighbor offsets** (the 6 directions, 3 axes) defined once as a module constant.
- **Walls**: stored as a `frozenset` of `(min(a,b), max(a,b))` edge keys, plus a fast
  membership structure. Blocked edges are skipped by `neighbors()`.
- **Win detection — incremental union-find (DSU):** two virtual nodes per player
  (e.g. TOP/BOTTOM for P1, LEFT/RIGHT for P2). When a stone is placed, union it with
  same-color wall-allowed neighbors and with any virtual edge node it touches. A player
  wins the instant their two virtual nodes share a root. This is O(α) per move and is the
  standard fast Hex win check — far better than a BFS after every move during MCTS.
  - `apply` (functional) recomputes/copies DSU; `make/undo` maintains a DSU with an undo log
    (union by rank without path compression, or a rollback stack) so undo is cheap.

## Wall generation + solvability (per spec)

```
generate_walls(n, n_walls, rng):
    repeat up to MAX_RETRIES:
        pick n_walls distinct random edges (uniformly over all interior adjacencies)
        graph := full 6-neighbor adjacency minus chosen edges
        if path_exists(graph, P1_top -> P1_bottom) and
           path_exists(graph, P2_left -> P2_right):       # BFS/DFS on empty board
            return walls
    raise BoardGenerationError   # n_walls too high to keep both players winnable
```

The solvability BFS/DFS runs on the **empty** board (occupancy doesn't matter for
"can a path ever exist") and uses the same wall-aware adjacency as the rest of the engine.

## Edge cases & invariants (become tests)

- Adjacency is **symmetric**: `b in neighbors(a)` ⇔ `a in neighbors(b)`, walls included.
- Border cells have fewer neighbors; corner handling correct for both axes.
- A wall **actually severs** connectivity: two cells adjacent only via a blocked edge are
  not connected.
- **Draws (walls only)**: a fully-filled *wall-free* board always has exactly one winner
  (Hex theorem). With walls (removed edges) the theorem no longer holds — a full board may
  leave both players unconnected, i.e. a **draw**. The engine therefore treats a full board
  as terminal (`is_terminal()` true, `winner()` None, `is_draw()` true). This is essential:
  otherwise an MCTS rollout would hang on an empty `legal_moves()`. Verified by a fuzz test
  (0 walls ⇒ always a winner; 10 walls ⇒ full board always terminal, draws do occur). See
  architecture R8.
- **Determinism**: same seed ⇒ identical walls and identical legal-move ordering.
- Solvability guarantee: `new_game` never returns a board where a player is pre-cut.
- `apply` does not mutate the receiver; `make`+`undo` returns to the exact prior state
  (board, current_player, DSU) — verified by round-trip tests.

## Testing strategy (TDD)

1. Coordinates/neighbors (symmetry, borders, 3-axis correctness).
2. Walls: generation count, determinism, severing, solvability guarantee, retry/raise.
3. Win detection: hand-built winning chains for each player; DSU vs. BFS cross-check
   (oracle test — brute BFS win check must agree with DSU on random positions).
4. No-draw fuzz test.
5. `make/undo` round-trip equals `apply`.
6. Performance smoke: N random playouts/second is logged (guards against regressions),
   not asserted as a hard threshold.

## Out of scope (later sub-projects)

Rendering, any MCTS/heuristic logic, experiment orchestration, CSV/plots. The engine knows
nothing about them.
