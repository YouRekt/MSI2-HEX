# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

This is a fresh academic project (MSI2 — Metody Sztucznej Inteligencji 2, Warsaw University of Technology) with **no source code yet**. The only content is the project spec at `docs/MSI___Project_2.pdf` (in Polish; `docs/` is gitignored). Everything below describes the *planned* system from that spec — read it before adding build/test commands or architecture details that don't yet exist.

## Goal

Apply **Monte Carlo Tree Search (MCTS)** to a modified game of **Hex** and empirically compare algorithm variants. The board is fixed at **9×9**. The classic rules are modified by adding **walls**: randomly placed, immutable edges that block movement in one of three directions (horizontal, diagonal-up, diagonal-down). Walls belong to neither player and are generated before the first move.

Key wall rules:
- Wall count is random but bounded (configs use 0 / 5 / 10 / 15 walls).
- After generation, a BFS/DFS check confirms both players can still connect their edges; if not, the board is regenerated.
- Walls stay fixed for the whole game.

## Players to implement (four approaches, compared head-to-head)

1. **UCT** — baseline MCTS (Upper Confidence Bound applied to Trees).
2. **UCT + RAVE** — Rapid Action Value Estimation on top of UCT.
3. **UCT + heuristic simulations** — UCT where playouts are Hex-guided rather than fully random.
4. **Heuristic player** — rule-based, no MCTS; serves as the baseline (prefers moves toward own connection, blocks opponent, avoids wall-cut regions, prefers central early moves).

## Planned tech stack (Python)

- **NumPy** — board representation and core computation.
- **Pygame** — local human-vs-computer GUI for manual testing.
- **pandas + matplotlib/seaborn** — auto-generated stats, tables, and plots for the final report.
- **PyPy or Numba** — only if MCTS simulation speed becomes a bottleneck; hot loops are the target.

## Critical design constraints

- **Reproducibility is mandatory.** All randomness (wall generation *and* simulation playouts) must flow through seeded `random` / `numpy.random`. Every experiment records its seed so runs can be replayed exactly.
- **Experiment logging.** Game results (timing, winner, simulation count, game length) are written to `.csv` files for later analysis.
- **Fair AI-vs-AI evaluation.** Each configuration is played twice with player order swapped, then averaged; at least 20 games per configuration with different seeds.

## Research hypotheses (what experiments must validate)

1. UCT wins ≥60% vs the heuristic player.
2. UCT+RAVE wins ≥55% vs plain UCT under limited simulations (~500/move).
3. Raising simulations 500→2000 improves MCTS win rate ≥10% but ≥2× move time.
4. Raising walls 5→15 shifts win rates ≥10% and shortens average game length ≥10%.

Metrics tracked: win %, average move-selection time, simulation count, game length, result stability (std dev).

## Conventions

- **Commit messages must be short.** Do not pad them.
- **Never add Claude/yourself as a co-author** on commits.
