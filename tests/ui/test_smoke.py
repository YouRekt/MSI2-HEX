import subprocess
import sys


def test_ui_package_imports():
    import hexmcts.ui  # noqa: F401
    from hexmcts.ui import theme
    assert theme.WINDOW_W == 900
    assert theme.WINDOW_H == 800
    assert theme.HEX_SIZE > 0


def test_reexports_present():
    from hexmcts.ui import GameController, Layout, build_session_row
    assert GameController and Layout and build_session_row


def test_module_smoke_boot_exits_zero():
    # Boots headless, renders one frame, exits cleanly.
    proc = subprocess.run(
        [sys.executable, "-m", "hexmcts.ui", "--smoke"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**_dummy_env()},
    )
    assert proc.returncode == 0, proc.stderr


def _dummy_env():
    import os
    e = dict(os.environ)
    e["SDL_VIDEODRIVER"] = "dummy"
    e["SDL_AUDIODRIVER"] = "dummy"
    return e


def test_menu_form_from_widgets_reads_selections():
    from hexmcts.ui.__main__ import build_menu_widgets, menu_form_from_widgets
    w = build_menu_widgets()
    w["tester"].text = "alice"
    w["seed"].text = "7"
    w["opponent"].index = 1     # "rave"
    w["difficulty"].index = 2   # "hard"
    w["human"].index = 1        # P2
    w["walls"].index = 2        # "C"
    form = menu_form_from_widgets(w)
    assert form.tester_id == "alice"
    assert form.seed == 7
    assert form.ai_variant == "rave"
    assert form.difficulty == "hard"
    assert form.human_player == 2
    assert form.wall_config == "C"
    assert form.player is None


def test_menu_renders_one_frame_headless():
    import pygame

    from hexmcts.ui import render, theme
    from hexmcts.ui.__main__ import build_menu_widgets
    pygame.init()
    surf = pygame.Surface((theme.WINDOW_W, theme.WINDOW_H))
    font = pygame.font.SysFont(None, theme.FONT_BODY)
    render.draw_menu(surf, font, build_menu_widgets())   # must not raise
