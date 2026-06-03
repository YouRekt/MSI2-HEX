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
    parameter. ``k == 0`` disables RAVE entirely (beta == 0).
    """
    if k <= 0 or n_amaf <= 0:
        return 0.0
    denom = n + n_amaf + (4.0 * n * n_amaf) / k
    if denom <= 0.0:
        return 0.0
    return n_amaf / denom


@dataclass
class RaveNode:
    """A search-tree node holding both real (UCT) and AMAF (RAVE) per-child stats."""

    untried_moves: list[Move]
    move: Move | None = None
    parent: RaveNode | None = None
    player_to_move: int = 0
    children: dict[Move, RaveNode] = field(default_factory=dict)

    n: dict[Move, int] = field(default_factory=dict)
    w: dict[Move, float] = field(default_factory=dict)
    n_amaf: dict[Move, int] = field(default_factory=dict)
    w_amaf: dict[Move, float] = field(default_factory=dict)

    n_self: int = 0

    def __post_init__(self) -> None:
        for m in self.untried_moves:
            self.n.setdefault(m, 0)
            self.w.setdefault(m, 0.0)
            self.n_amaf.setdefault(m, 0)
            self.w_amaf.setdefault(m, 0.0)

    def real_update(self, move: Move, z: float) -> None:
        self.n[move] = self.n.get(move, 0) + 1
        self.w[move] = self.w.get(move, 0.0) + z

    def q(self, move: Move) -> float:
        c = self.n.get(move, 0)
        return self.w[move] / c if c > 0 else 0.0

    def amaf_update(self, move: Move, z: float) -> None:
        self.n_amaf[move] = self.n_amaf.get(move, 0) + 1
        self.w_amaf[move] = self.w_amaf.get(move, 0.0) + z

    def q_amaf(self, move: Move) -> float:
        c = self.n_amaf.get(move, 0)
        return self.w_amaf[move] / c if c > 0 else 0.0


# ---------------------------------------------------------------------------
# UCTRavePlayer: blended UCT/RAVE selection + AMAF backprop
# ---------------------------------------------------------------------------
import math  # noqa: E402

import numpy as np  # noqa: E402

from hexmcts.engine import GameState, PlayerId  # noqa: E402
from hexmcts.players.uct import RandomPlayout  # noqa: E402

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
        for parent, child in zip(path, path[1:], strict=False):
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
