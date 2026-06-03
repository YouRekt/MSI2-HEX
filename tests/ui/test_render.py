"""Headless render checks: the draw functions must run without raising (visual
correctness is covered by the manual checklist). conftest forces the dummy SDL driver."""
from unittest.mock import patch

import pygame

from hexmcts.engine import GameState, HexConfig
from hexmcts.ui import render, theme
from hexmcts.ui.layout import Layout


def _surf_font():
    pygame.init()
    surf = pygame.Surface((theme.WINDOW_W, theme.WINDOW_H))
    font = pygame.font.SysFont(None, 22)
    return surf, font


def test_full_frame_render_runs_with_walls():
    s = GameState.new_game(HexConfig(size=9, n_walls=5), seed=2)
    lay = Layout(n=s.n)
    surf, _ = _surf_font()
    render.draw_board(surf, lay, s)
    render.draw_walls(surf, lay, s)   # iterates s.walls.blocked edge tuples
    render.draw_stones(surf, lay, s)


def test_result_overlay_draw_banner_no_exception():
    # winner() == None is the draw case (R8): banner says "Draw", no chain highlight.
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    surf, font = _surf_font()
    with patch.object(GameState, "winner", return_value=None):
        render.draw_result_overlay(surf, font, s)  # must not raise on a draw


def test_result_overlay_win_banner_no_exception():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    surf, font = _surf_font()
    with patch.object(GameState, "winner", return_value=1):
        render.draw_result_overlay(surf, font, s)


def test_draw_hud_bar_runs():
    s = GameState.new_game(HexConfig(size=9, n_walls=5), seed=2)
    surf, font = _surf_font()
    render.draw_hud_bar(
        surf, font, s, n_moves=3, elapsed_s=12.4, ai_pending=True, spinner_phase=1.0
    )


def test_draw_winning_chain_runs_and_handles_empty():
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    lay = Layout(n=s.n)
    surf, _ = _surf_font()
    render.draw_winning_chain(surf, lay, s, [0, 9, 18])
    render.draw_winning_chain(surf, lay, s, [])


def test_draw_menu_runs():
    from hexmcts.ui.widgets import Button, SegmentedControl, TextField
    surf, font = _surf_font()
    widgets = {
        "tester": TextField(rect=(10, 10, 200, 30), text="alice"),
        "opponent": SegmentedControl(rect=(10, 60, 400, 40),
                                     options=["uct", "rave", "uct_heur", "heuristic"], index=0),
        "difficulty": SegmentedControl(rect=(10, 110, 300, 40),
                                       options=["easy", "medium", "hard"], index=1),
        "start": Button(rect=(10, 200, 120, 40), label="Start", key="start"),
    }
    render.draw_menu(surf, font, widgets)


def test_draw_result_runs():
    from hexmcts.ui.widgets import Button
    s = GameState.new_game(HexConfig(size=9, n_walls=0), seed=1)
    surf, font = _surf_font()
    buttons = [Button(rect=(10, 300, 120, 40), label="Play Again", key="again"),
               Button(rect=(140, 300, 120, 40), label="Menu", key="menu")]
    render.draw_result(surf, font, s, rating=3, buttons=buttons)
