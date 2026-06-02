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
