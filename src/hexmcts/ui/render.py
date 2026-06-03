"""Thin pygame drawing helpers. No game logic; no geometry re-derivation.

All board geometry comes from Layout; all model truth comes from GameState.
Visual correctness (colors, chain highlight, spinner) is verified by the
manual checklist, not automated tests.
"""
from __future__ import annotations

import math

import pygame
from pygame import gfxdraw

from hexmcts.engine import GameState

from . import theme
from .layout import Layout
from .widgets import Button, SegmentedControl, StarRating, TextField

SQRT3 = math.sqrt(3.0)
# Cells are drawn slightly smaller than their pitch so the dark background shows through
# as thin separators between hexes; walls are drawn in those gaps.
CELL_SCALE = 0.90


def hex_polygon(layout: Layout, move: int, scale: float = 1.0) -> list[tuple[float, float]]:
    cx, cy = layout.cell_to_pixel(move)
    s = layout.size * scale
    pts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(60 * k + 30)   # pointy-top: first vertex at 30 deg
        pts.append((cx + s * math.cos(ang), cy + s * math.sin(ang)))
    return pts


def _ipts(layout: Layout, move: int, scale: float) -> list[tuple[int, int]]:
    return [(int(round(x)), int(round(y))) for x, y in hex_polygon(layout, move, scale)]


def _fill_hex(surf: pygame.Surface, points: list[tuple[int, int]], color) -> None:
    # Antialiased filled hexagon: gfxdraw smooths the edges (plain polygon is jagged).
    gfxdraw.filled_polygon(surf, points, color)
    gfxdraw.aapolygon(surf, points, color)


def draw_board(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    surf.fill(theme.BG)
    for move in range(state.n * state.n):
        _fill_hex(surf, _ipts(layout, move, CELL_SCALE), theme.CELL_FILL)
    _draw_outer_border(surf, layout, state.n)


def _neighbor_rc(layout: Layout, center, va, vb) -> tuple[int, int]:
    # Reflect the cell centre across an edge midpoint to land on the adjacent cell's
    # centre, then invert the axial->pixel formula to recover its (row, col).
    mx, my = (va[0] + vb[0]) / 2.0, (va[1] + vb[1]) / 2.0
    ncx, ncy = 2.0 * mx - center[0], 2.0 * my - center[1]
    ox, oy = layout.origin
    s = layout.size
    r = (ncy - oy) / (1.5 * s)
    c = (ncx - ox) / (s * SQRT3) - r / 2.0
    return round(r), round(c)


def _draw_outer_border(surf: pygame.Surface, layout: Layout, n: int) -> None:
    # Trace only the board's outer perimeter: for each cell edge whose neighbour is
    # off-board, draw it in the owning player's colour. A column neighbour out of range
    # is a P2 (left/right) edge; otherwise a row neighbour out of range is P1 (top/bottom).
    w = theme.GOAL_BORDER_W
    for move in range(n * n):
        center = layout.cell_to_pixel(move)
        pts = hex_polygon(layout, move, 1.0)
        for k in range(6):
            va, vb = pts[k], pts[(k + 1) % 6]
            rr, cc = _neighbor_rc(layout, center, va, vb)
            if 0 <= rr < n and 0 <= cc < n:
                continue  # interior shared edge
            color = theme.P2_COLOR if (cc < 0 or cc >= n) else theme.P1_COLOR
            a_i, b_i = (int(va[0]), int(va[1])), (int(vb[0]), int(vb[1]))
            pygame.draw.line(surf, color, a_i, b_i, w)
            # round the joints so the zigzag reads as one continuous border
            pygame.draw.circle(surf, color, a_i, w // 2)
            pygame.draw.circle(surf, color, b_i, w // 2)


def draw_walls(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    # Walls sit in the gap on the shared edge between two hex fields.
    for a, b in state.walls.blocked:
        p1, p2 = layout.wall_segment(a, b)
        pygame.draw.line(surf, theme.WALL, p1, p2, theme.WALL_W)


def draw_stones(surf: pygame.Surface, layout: Layout, state: GameState) -> None:
    # A placed field is just its hex filled flat with the player's colour (no glow).
    for move in range(state.n * state.n):
        owner = int(state.board[move])
        if owner == 0:
            continue
        _fill_hex(surf, _ipts(layout, move, CELL_SCALE), theme.player_color(owner))


def draw_hover_highlight(
    surf: pygame.Surface, layout: Layout, state: GameState, hover_move: int | None
) -> None:
    if hover_move is None:
        return
    if hover_move not in state.legal_moves():
        return
    pts = hex_polygon(layout, hover_move, CELL_SCALE)
    pygame.draw.polygon(surf, theme.HIGHLIGHT, pts, theme.HIGHLIGHT_W)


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


def draw_hud_bar(
    surf: pygame.Surface,
    font: pygame.font.Font,
    state: GameState,
    n_moves: int,
    elapsed_s: float,
    ai_pending: bool,
    spinner_phase: float,
) -> None:
    bar_h = 48
    pygame.draw.rect(surf, theme.PANEL, pygame.Rect(0, 0, theme.WINDOW_W, bar_h))
    cy = bar_h // 2
    surf.blit(font.render("Hex MCTS", True, theme.TEXT), (16, cy - 10))

    # Current-player colour swatch + label.
    swatch_x = 150
    pygame.draw.circle(surf, theme.player_color(state.current_player), (swatch_x + 8, cy), 8)
    surf.blit(
        font.render(f"Player {state.current_player}", True, theme.TEXT),
        (swatch_x + 22, cy - 10),
    )

    surf.blit(font.render(f"Moves: {n_moves}", True, theme.TEXT), (320, cy - 10))

    total = int(elapsed_s)
    timer = f"{total // 60:02d}:{total % 60:02d}"
    surf.blit(font.render(timer, True, theme.TEXT), (440, cy - 10))

    if ai_pending:
        dots = "." * (1 + int(spinner_phase) % 3)
        surf.blit(font.render(f"AI thinking{dots}", True, theme.TEXT), (560, cy - 10))


def draw_winning_chain(
    surf: pygame.Surface, layout: Layout, state: GameState, chain: list[int]
) -> None:
    if not chain:
        return
    for move in chain:
        pts = hex_polygon(layout, move, CELL_SCALE)
        pygame.draw.polygon(surf, theme.WIN_CHAIN, pts, theme.HIGHLIGHT_W)


def _draw_button(surf: pygame.Surface, font: pygame.font.Font, btn: Button) -> None:
    x, y, w, h = btn.rect
    rect = pygame.Rect(x, y, w, h)
    pygame.draw.rect(surf, theme.PANEL, rect, border_radius=theme.BTN_RADIUS)
    label = font.render(btn.label, True, theme.TEXT)
    surf.blit(label, label.get_rect(center=rect.center))


def draw_menu(surf: pygame.Surface, font: pygame.font.Font, widgets: dict) -> None:
    surf.fill(theme.BG)
    for widget in widgets.values():
        if isinstance(widget, Button):
            _draw_button(surf, font, widget)
        elif isinstance(widget, SegmentedControl):
            x, y, w, h = widget.rect
            n = len(widget.options)
            seg_w = w / n
            for i, opt in enumerate(widget.options):
                box = pygame.Rect(int(x + i * seg_w), y, int(seg_w), h)
                fill = theme.ACCENT if i == widget.index else theme.PANEL
                pygame.draw.rect(surf, fill, box)
                txt = font.render(opt, True, theme.TEXT)
                surf.blit(txt, txt.get_rect(center=box.center))
        elif isinstance(widget, TextField):
            x, y, w, h = widget.rect
            rect = pygame.Rect(x, y, w, h)
            pygame.draw.rect(surf, theme.PANEL, rect)
            txt = font.render(widget.text, True, theme.TEXT)
            surf.blit(txt, (x + 6, y + (h - txt.get_height()) // 2))
        elif isinstance(widget, StarRating):
            _draw_stars(surf, font, widget.rect[0], widget.rect[1], widget.value)


def _draw_stars(surf: pygame.Surface, font: pygame.font.Font, x: int, y: int, rating: int) -> None:
    for i in range(5):
        color = theme.HIGHLIGHT if i < rating else theme.TEXT_DIM
        glyph = "★" if i < rating else "☆"
        surf.blit(font.render(glyph, True, color), (x + i * 28, y))


def draw_result(
    surf: pygame.Surface,
    font: pygame.font.Font,
    state: GameState,
    rating: int,
    buttons: list[Button],
) -> None:
    overlay = pygame.Surface((theme.WINDOW_W, theme.WINDOW_H), pygame.SRCALPHA)
    overlay.fill(theme.DIM_OVERLAY)
    surf.blit(overlay, (0, 0))

    winner = state.winner()
    msg = "Draw" if winner is None else f"Player {winner} wins"
    surf.blit(font.render(msg, True, (255, 255, 255)), (theme.WINDOW_W // 2 - 90, 120))

    _draw_stars(surf, font, theme.WINDOW_W // 2 - 70, 200, rating)

    for btn in buttons:
        _draw_button(surf, font, btn)
