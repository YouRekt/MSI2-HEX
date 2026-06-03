"""Entry point: `python -m hexmcts.ui` (interactive) / `--smoke` (one headless frame).

Real pygame lives only here; the controller stays pure/headless. This module builds the
MENU widgets, translates pygame events into ClickEvent / widget calls, launches AIWorker on
AI turns, draws each screen, and appends one session row per finished game.
"""
from __future__ import annotations

import queue
import sys
import time

import pygame

from . import render, theme
from .chain import winning_chain
from .controller import (
    AIResultEvent,
    AIWorker,
    ClickEvent,
    GameController,
    MenuForm,
    Screen,
)
from .session import DEFAULT_RESULTS_PATH, append_session_row
from .widgets import Button, SegmentedControl, StarRating, TextField

OPPONENTS = ["uct", "rave", "uct_heur", "heuristic"]
DIFFICULTIES = ["easy", "medium", "hard"]
HUMAN = ["P1", "P2"]
WALLS = ["A", "B", "C", "D"]


class RandomFallbackPlayer:
    """Cheap built-in opponent used only for the --smoke one-frame boot."""

    name = "Random"

    def choose_move(self, state, rng):
        moves = state.legal_moves()
        return int(moves[rng.integers(len(moves))])

    def reset(self) -> None:
        pass


def build_menu_widgets() -> dict:
    cx = 60
    return {
        "tester": TextField(rect=(cx, 70, 320, 36), text="tester"),
        "seed": TextField(rect=(cx, 140, 160, 36), text="1", digits_only=True),
        "opponent": SegmentedControl(rect=(cx, 210, 600, 44), options=OPPONENTS, index=0),
        "difficulty": SegmentedControl(rect=(cx, 280, 360, 44), options=DIFFICULTIES, index=1),
        "human": SegmentedControl(rect=(cx, 350, 240, 44), options=HUMAN, index=0),
        "walls": SegmentedControl(rect=(cx, 420, 360, 44), options=WALLS, index=1),
        "start": Button(rect=(cx, 500, 180, 50), label="Start game", key="start"),
    }


def menu_form_from_widgets(w: dict) -> MenuForm:
    seed_text = w["seed"].text
    seed = int(seed_text) if seed_text else 0
    return MenuForm(
        tester_id=w["tester"].text or "anon",
        seed=seed,
        wall_config=WALLS[w["walls"].index],
        human_player=w["human"].index + 1,
        player=None,
        ai_variant=OPPONENTS[w["opponent"].index],
        difficulty=DIFFICULTIES[w["difficulty"].index],
    )


def _in_rect(rect, pos) -> bool:
    x, y, w, h = rect
    px, py = pos
    return x <= px <= x + w and y <= py <= y + h


def _key_name(event) -> str:
    if event.key == pygame.K_BACKSPACE:
        return "backspace"
    return event.unicode


def _default_form() -> MenuForm:
    return MenuForm(
        tester_id="smoke",
        seed=1,
        wall_config="B",
        human_player=1,
        player=RandomFallbackPlayer(),
    )


def _draw_play_like(surf, font, controller, spinner_phase: float) -> None:
    render.draw_board(surf, controller.layout, controller.state)
    render.draw_walls(surf, controller.layout, controller.state)
    render.draw_stones(surf, controller.layout, controller.state)
    if controller.screen == Screen.PLAY:
        hover = controller.layout.pixel_to_cell(pygame.mouse.get_pos())
        render.draw_hover_highlight(surf, controller.layout, controller.state, hover)
    render.draw_hud_bar(
        surf, font, controller.state, controller.n_moves, controller.elapsed_s,
        controller.ai_pending, spinner_phase,
    )


def run_smoke() -> int:
    pygame.init()
    surf = pygame.display.set_mode((theme.WINDOW_W, theme.WINDOW_H))
    font = pygame.font.SysFont(None, theme.FONT_BODY)
    controller = GameController()
    controller.start_game(_default_form())
    _draw_play_like(surf, font, controller, spinner_phase=0.0)
    pygame.display.flip()
    pygame.quit()
    return 0


def run_interactive() -> int:
    pygame.init()
    surf = pygame.display.set_mode((theme.WINDOW_W, theme.WINDOW_H))
    pygame.display.set_caption("Hex - human vs computer")
    font = pygame.font.SysFont(None, theme.FONT_BODY)
    clock = pygame.time.Clock()

    controller = GameController()
    widgets = build_menu_widgets()
    focused: str | None = None
    result_buttons = [
        Button(rect=(230, 540, 160, 50), label="Play Again", key="again"),
        Button(rect=(410, 540, 160, 50), label="New Game", key="new"),
        Button(rect=(590, 540, 110, 50), label="Quit", key="quit"),
    ]
    star = StarRating(rect=(330, 470, 250, 50), value=0)
    ai_out: queue.Queue[AIResultEvent] = queue.Queue()
    spinner_phase = 0.0
    session_written = False
    running = True

    while running:
        now = time.monotonic()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif controller.screen == Screen.MENU:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    focused = None
                    for key, wdg in widgets.items():
                        if isinstance(wdg, SegmentedControl) and _in_rect(wdg.rect, event.pos):
                            wdg.click(event.pos)
                        elif isinstance(wdg, TextField) and _in_rect(wdg.rect, event.pos):
                            focused = key
                    if widgets["start"].hit(event.pos):
                        try:
                            controller.start_game(menu_form_from_widgets(widgets))
                            session_written = False
                            star.value = 0
                        except Exception:  # noqa: BLE001 - bad board/seed: stay on menu
                            pass
                elif event.type == pygame.KEYDOWN and focused is not None:
                    widgets[focused].key(_key_name(event))
            elif controller.screen == Screen.PLAY:
                if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                        and controller.is_human_turn()):
                    controller.handle_click(ClickEvent(event.pos), now=now)
            elif controller.screen == Screen.RESULT:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if _in_rect(star.rect, event.pos):
                        controller.set_rating(star.click(event.pos))
                    for b in result_buttons:
                        if b.hit(event.pos):
                            if not session_written:
                                append_session_row(
                                    DEFAULT_RESULTS_PATH, controller.finish_session_row()
                                )
                                session_written = True
                            if b.key == "again":
                                controller.play_again()
                            elif b.key == "new":
                                controller.new_game()
                            else:
                                running = False

        if (controller.screen == Screen.PLAY and controller.is_ai_turn()
                and not controller.ai_pending and controller.ai_error is None):
            token = controller.request_ai_move()
            AIWorker(
                player=controller.form.player, state=controller.state.clone(),
                rng=controller.rng, token=token, out=ai_out,
            ).run_async()

        try:
            controller.handle_ai_result(ai_out.get_nowait(), now=now)
        except queue.Empty:
            pass

        spinner_phase += 0.08
        surf.fill(theme.BG)
        if controller.screen == Screen.MENU:
            render.draw_menu(surf, font, widgets)
        else:
            _draw_play_like(surf, font, controller, spinner_phase)
            if controller.screen == Screen.RESULT:
                render.draw_winning_chain(
                    surf, controller.layout, controller.state, winning_chain(controller.state)
                )
                render.draw_result(
                    surf, font, controller.state, controller.difficulty_rating, result_buttons
                )
        pygame.display.flip()
        clock.tick(theme.FPS)

    pygame.quit()
    return 0


def main(argv: list[str]) -> int:
    if "--smoke" in argv:
        return run_smoke()
    return run_interactive()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
