"""Thin pygame drawing helpers. No game logic; no geometry re-derivation.

All board geometry comes from Layout; all model truth comes from GameState.
Visual correctness (colors, chain highlight, spinner) is verified by the
manual checklist, not automated tests.
"""
from __future__ import annotations

import math

import pygame

from hexmcts.engine import GameState

from . import theme
from .layout import Layout


def hex_polygon(layout: Layout, move: int) -> list[tuple[float, float]]:
    cx, cy = layout.cell_to_pixel(move)
    s = layout.size
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)   # pointy-top: first vertex at 30 deg
        pts.append((cx + s * math.cos(ang), cy + s * math.sin(ang)))
    return pts


def draw_board(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    surf.fill(theme.BG)
    for move in range(state.n * state.n):
        poly = hex_polygon(layout, move)
        pygame.draw.polygon(surf, theme.CELL_FILL, poly)
        pygame.draw.polygon(surf, theme.HEX_BORDER, poly, theme.HEX_BORDER_W)
    _draw_goal_borders(surf, layout, state.n)


def _draw_goal_borders(surf: pygame.Surface, layout: Layout, n: int) -> None:
    # Tint board edges with the owning player's color (P1 top/bottom, P2 left/right).
    for c in range(n):
        _outline_cell(surf, layout, 0 * n + c, theme.P1_COLOR)
        _outline_cell(surf, layout, (n - 1) * n + c, theme.P1_COLOR)
    for r in range(n):
        _outline_cell(surf, layout, r * n + 0, theme.P2_COLOR)
        _outline_cell(surf, layout, r * n + (n - 1), theme.P2_COLOR)


def _outline_cell(surf: pygame.Surface, layout: Layout, move: int, color) -> None:
    pygame.draw.polygon(surf, color, hex_polygon(layout, move), theme.GOAL_BORDER_W)


def draw_walls(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    for a, b in state.walls.blocked:
        p1, p2 = layout.wall_segment(a, b)
        pygame.draw.line(surf, theme.WALL, p1, p2, theme.WALL_W)


def draw_stones(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    radius = int(layout.size * theme.STONE_INSET)
    for move in range(state.n * state.n):
        owner = int(state.board[move])
        if owner == 0:
            continue
        cx, cy = layout.cell_to_pixel(move)
        pygame.draw.circle(surf, theme.player_color(owner), (int(cx), int(cy)), radius)


def draw_hover_highlight(
    surf: pygame.Surface, layout: Layout, state: GameState, hover_move: int | None
) -> None:
    if hover_move is None:
        return
    if hover_move not in state.legal_moves():
        return
    pygame.draw.polygon(surf, theme.HIGHLIGHT, hex_polygon(layout, hover_move), theme.HIGHLIGHT_W)


def draw_hud(
    surf: pygame.Surface,
    font: pygame.font.Font,
    state: GameState,
    n_moves: int,
    elapsed_s: float,
    ai_pending: bool,
    spinner_phase: float,
) -> None:
    lines = [
        f"Player: {state.current_player}",
        f"Moves: {n_moves}",
        f"Time: {elapsed_s:5.1f}s",
    ]
    y = theme.WINDOW_H - 90
    for line in lines:
        surf.blit(font.render(line, True, theme.TEXT), (16, y))
        y += 24
    if ai_pending:
        _draw_spinner(surf, font, spinner_phase)


def _draw_spinner(surf: pygame.Surface, font: pygame.font.Font, phase: float) -> None:
    dots = "." * (1 + int(phase) % 3)
    surf.blit(font.render(f"AI thinking{dots}", True, theme.SPINNER), (200, theme.WINDOW_H - 66))


def draw_result_overlay(
    surf: pygame.Surface, font: pygame.font.Font, state: GameState
) -> None:
    overlay = pygame.Surface((theme.WINDOW_W, theme.WINDOW_H), pygame.SRCALPHA)
    overlay.fill(theme.DIM_OVERLAY)
    surf.blit(overlay, (0, 0))
    winner = state.winner()
    # winner is None when the board is full but neither player connected (draw).
    # On a draw, skip the winning-chain highlight (no chain to trace).
    if winner is None:
        msg = "Draw"
    else:
        msg = f"Player {winner} wins"
    surf.blit(font.render(msg, True, (255, 255, 255)), (theme.WINDOW_W // 2 - 90, 40))
