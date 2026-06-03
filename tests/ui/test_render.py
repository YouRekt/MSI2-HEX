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
