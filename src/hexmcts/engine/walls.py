"""Walls: immutable set of blocked edges between adjacent cells (architecture D5)."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from .geometry import raw_neighbors, to_index, to_rc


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


def _path_exists(
    n: int, walls: Walls, sources: list[int], is_target: Callable[[int], bool]
) -> bool:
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
    if n_walls > len(edges):
        raise BoardGenerationError(f"no solvable layout for n={n}, n_walls={n_walls}")
    for _ in range(MAX_RETRIES):
        chosen_rows = rng.choice(len(edges), size=n_walls, replace=False)
        walls = Walls(frozenset(edges[i] for i in chosen_rows))
        if both_players_connectable(n, walls):
            return walls
    raise BoardGenerationError(f"no solvable layout for n={n}, n_walls={n_walls}")
