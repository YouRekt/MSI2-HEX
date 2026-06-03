"""Entry point: `python -m hexmcts.ui` (interactive) / `--smoke` (one headless frame).

Real pygame lives only here; the controller stays pure/headless. This module
translates pygame events into ClickEvent, launches AIWorker on AI turns, and
drains the result queue into the controller each frame.
"""
from __future__ import annotations

import queue
import sys
import time

import pygame

from . import render, theme
from .controller import (
    AIResultEvent,
    AIWorker,
    ClickEvent,
    GameController,
    MenuForm,
    Screen,
)


class RandomFallbackPlayer:
    """Minimal built-in opponent used until a sub-project #3 Player is wired in."""

    name = "Random"

    def __init__(self) -> None:
        pass

    def choose_move(self, state, rng):
        moves = state.legal_moves()
        return int(moves[rng.integers(len(moves))])

    def reset(self) -> None:
        pass


def _default_form() -> MenuForm:
    return MenuForm(
        tester_id="smoke",
        seed=1,
        wall_config="B",
        human_player=1,
        player=RandomFallbackPlayer(),
    )


def _render_frame(
    surf: pygame.Surface,
    font: pygame.font.Font,
    controller: GameController,
    hover_move: int | None,
    spinner_phase: float,
) -> None:
    state = controller.state
    render.draw_board(surf, controller.layout, state)
    render.draw_walls(surf, controller.layout, state)
    render.draw_stones(surf, controller.layout, state)
    if controller.screen == Screen.PLAY:
        render.draw_hover_highlight(surf, controller.layout, state, hover_move)
    render.draw_hud(
        surf, font, state, controller.n_moves, controller.elapsed_s,
        controller.ai_pending, spinner_phase,
    )
    if controller.screen == Screen.RESULT:
        render.draw_result_overlay(surf, font, state)


def run_smoke() -> int:
    pygame.init()
    surf = pygame.display.set_mode((theme.WINDOW_W, theme.WINDOW_H))
    font = pygame.font.SysFont(None, 22)
    controller = GameController()
    controller.start_game(_default_form())
    _render_frame(surf, font, controller, hover_move=None, spinner_phase=0.0)
    pygame.display.flip()
    pygame.quit()
    return 0


def run_interactive() -> int:
    pygame.init()
    surf = pygame.display.set_mode((theme.WINDOW_W, theme.WINDOW_H))
    pygame.display.set_caption("Hex — human vs computer")
    font = pygame.font.SysFont(None, 22)
    clock = pygame.time.Clock()

    controller = GameController()
    controller.start_game(_default_form())   # [PRODUCT] real Menu UI is a follow-up
    ai_out: queue.Queue[AIResultEvent] = queue.Queue()
    worker: AIWorker | None = None
    spinner_phase = 0.0
    running = True

    while running:
        now = time.monotonic()
        hover_move = controller.layout.pixel_to_cell(pygame.mouse.get_pos())

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if controller.screen == Screen.PLAY and controller.is_human_turn():
                    controller.handle_click(ClickEvent(event.pos), now=now)

        # Launch the AI search on a worker thread (one at a time). Stop if a prior
        # search failed (ai_error set) so we don't relaunch a failing player every frame.
        if controller.is_ai_turn() and not controller.ai_pending and controller.ai_error is None:
            token = controller.request_ai_move()
            worker = AIWorker(
                player=controller.form.player,
                state=controller.state.clone(),
                rng=controller.rng,
                token=token,
                out=ai_out,
            )
            worker.run_async()

        # Drain any AI result and apply it exactly once.
        try:
            evt = ai_out.get_nowait()
            controller.handle_ai_result(evt, now=now)
        except queue.Empty:
            pass

        spinner_phase += 0.08
        _render_frame(surf, font, controller, hover_move, spinner_phase)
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
