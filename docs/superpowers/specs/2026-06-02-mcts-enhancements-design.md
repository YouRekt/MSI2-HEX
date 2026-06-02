# Sub-project 4 — MCTS Enhancements Design (RAVE + Heuristic Simulations)

Date: 2026-06-02
Status: Accepted (PM may veto)
Depends on: [architecture decisions](2026-06-02-architecture-decisions.md), [engine design](2026-06-02-hex-game-engine-design.md), sub-project 3 (UCT + pluggable playout policy)

## Purpose

Two head-to-head-comparable enhancements over sub-project 3's baseline UCT, each shipped as
a variant `Player`. Both **extend** the existing tree and playout seam — they do not rewrite
the search. (1) **UCT+RAVE** adds AMAF statistics and a beta-blended selection score to win
more per simulation under tight budgets. (2) **UCT+HeuristicSim** swaps the random rollout for
a Hex-aware playout policy. Both stay seeded/reproducible (D6) and depend only on the
`GameState` contract.

## How it slots into sub-project 3

Sub-project 3 gives us: a `UCTPlayer` with a tree whose nodes store per-child `N` (visits) and
`W` (value sum); a `PlayoutPolicy` seam (default `RandomPlayout`); and a `HeuristicPlayer` whose
move-scoring ideas we reuse. Both enhancements are new classes in `src/hexmcts/players/`,
constructed with the same `Player` protocol (`choose_move(state, rng) -> Move`, `reset()`).

```python
class UCTRavePlayer:          # players/uct_rave.py
    name = "UCT+RAVE"
    def __init__(self, n_sims: int, c_uct: float, rave_equiv: int = 1000, *, ...): ...

class UCTHeuristicSimPlayer:  # players/uct_heuristic_sim.py — UCTPlayer with policy swapped
    name = "UCT+HeuristicSim"
    def __init__(self, n_sims: int, c_uct: float, bias: float = 3.0, *, ...): ...

class HeuristicPlayout:       # implements the existing PlayoutPolicy seam
    def rollout(self, state: GameState, rng: np.random.Generator) -> Player | None: ...
```

The two are independent and composable (a RAVE player may also use the heuristic playout); the
benchmark compares each, and optionally the combination, against plain UCT.

## Enhancement 1 — UCT + RAVE (Gelly & Silver)

**AMAF statistics.** Each tree node additionally stores, per legal move `m`, an AMAF visit count
`Ñ(m)` and value sum `W̃(m)`. The AMAF ("all-moves-as-first") value treats a move as if it had
been played from that node whenever it appears *anywhere later* in the simulation by the player
to move at that node.

**Selection score.** For child move `m` at node `s`, blend the UCT mean `Q(m)=W(m)/N(m)` with the
RAVE mean `Q̃(m)=W̃(m)/Ñ(m)`:

```
score(m) = (1 - β(m)) · Q(m) + β(m) · Q̃(m)  +  c_uct · sqrt( ln N(s) / N(m) )
β(m)     = Ñ(m) / ( N(m) + Ñ(m) + 4·N(m)·Ñ(m)/k )     # Silver's minimum-MSE schedule
```

`k` is the **RAVE equivalence parameter** — the visit count at which UCT and RAVE are weighted
equally. A simpler, common alternative `β = sqrt(k / (3·N(m) + k))` is acceptable; the doc commits
to the MSE form and lists the simpler one as a fallback. As `N(m)` grows, `β→0` and the player
converges to plain UCT; early on, `β≈1` so the abundant AMAF samples dominate.

**Backprop / AMAF update.** During backprop we already walk the path of tree nodes. We additionally
keep the ordered list of moves played in this simulation (tree moves + playout moves) tagged by the
player who made each. At each node on the path, for every later move `m` made *by the player to move
at that node* and not already credited at this node in this simulation (first-occurrence guard), we do
`Ñ(m) += 1; W̃(m) += z` with the same outcome `z` used for the UCT update. This is the standard
"update AMAF for first occurrence per node" rule.

**Why it helps under limited budgets.** RAVE shares evidence across the tree: one simulation updates
many moves' AMAF stats, so move estimates stabilize far faster than per-node UCT counts at ~500
sims/move. Hex rewards this — a strong connecting move tends to be strong regardless of *when* it is
played — so AMAF correlation is high. The spec hypothesizes **UCT+RAVE ≥ 55% win rate vs plain UCT at
~500 sims/move**; advantage is expected to shrink as the budget grows and β decays.

## Enhancement 2 — UCT + Heuristic Simulations

Replace `RandomPlayout` with `HeuristicPlayout` implementing the same seam. From the current rollout
state it scores empty cells with a cheap Hex-aware heuristic and samples a move proportional to score
(softmax / weighted choice), keeping it stochastic for tree diversity and reproducibility.

Move score (reusing sub-project 3's heuristic player ideas, all via `neighbors()` so walls are
respected automatically):
- **Connection-building (+):** cell that joins/extends the mover's own groups toward its two target
  edges (uses the engine DSU groups / a bridge check).
- **Blocking (+):** cell on the opponent's shortest remaining edge-to-edge path.
- **Wall-cut / dead-region avoidance (−):** down-weight cells whose wall-aware degree is so reduced
  that they cannot contribute to a winning chain (a near-isolated cell behind walls).

A `bias` strength `b` controls determinism: weights `∝ exp(b·score)`; `b=0` reduces exactly to random
playout (useful as a control). All sampling uses the passed `np.random.Generator` — no global RNG.

## Edge cases & invariants (become tests)

- Both variants only ever return a **legal** move (sampled/selected from `legal_moves()`); every
  simulation reaches a terminal state and `winner()` is well-defined (Hex cannot draw, D4).
- **Determinism:** same seed + same state ⇒ identical chosen move, AMAF tables, and rollout paths.
- **RAVE → UCT limit:** with `k=0` (or AMAF disabled) the selection score equals baseline UCT exactly.
- **AMAF first-occurrence guard:** a move is credited at most once per node per simulation; AMAF and
  real counts satisfy `Ñ(m) ≥ N(m)` is *not* required, but both are non-negative and monotonic.
- **Heuristic playout** never selects an occupied/illegal cell; `bias=0` is statistically
  indistinguishable from random playout.
- Tree reuse / `reset()` clears AMAF tables between games.

## Testing strategy

1. **RAVE statistics correctness:** hand-built tiny game; assert `Ñ`/`W̃` updates match a brute-force
   recomputation over the recorded simulation move list (first-occurrence-per-node oracle). Assert
   `β` matches the formula and decays to ~0 as `N(m)` grows.
2. **Legality + termination:** fuzz many states (incl. boards with walls, configs A–D); every
   `choose_move` returns a legal move; every internal playout terminates with a winner.
3. **Determinism:** same seed replays bit-for-bit for move choice and internal RNG draws.
4. **Limit checks:** `k=0`/`bias=0` collapse to the sub-project-3 baselines (cross-check vs `UCTPlayer`).
5. **Heuristic sanity:** weighted sampler honors the RNG; obvious connecting/blocking moves get higher
   weight than random cells.
6. **Benchmark hook:** a thin, deterministic API `play_match(playerA, playerB, n_games, base_seed) ->
   wins` used to measure win-rate vs plain UCT at a fixed sim budget. A 2-game smoke wiring runs in
   tests; the **real** statistically-significant comparison is run by the sub-project 5 experiment
   harness, not here.

## Assumptions (PRODUCT / tunable — supervisor may overrule)

- **[PRODUCT]** RAVE equivalence constant `k` default **1000** (typical for board games at this budget).
- **[PRODUCT]** Beta schedule = Silver minimum-MSE form; simpler `sqrt(k/(3N+k))` is the documented fallback.
- **[PRODUCT]** Heuristic-rollout bias strength `b` default **3.0**; `b=0` is the random-playout control.
- **[PRODUCT]** Heuristic feature weights (connection vs block vs dead-region) start equal and are tuned by sub-project 5.
- AMAF is maintained per tree node (not a single global table); revisit if memory at higher budgets bites.

## Out of scope

Config sweeps, CSV logging, plots, and the statistically-significant win-rate study (sub-project 5);
any change to the engine, the baseline UCT tree mechanics, or the `Player`/`PlayoutPolicy` contracts
themselves (we only consume them). No Numba/perf work unless profiling later flags the playout as the
bottleneck (D1).
