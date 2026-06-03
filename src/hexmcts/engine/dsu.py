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
