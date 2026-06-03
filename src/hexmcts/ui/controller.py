"""Headless turn-loop state machine: Menu -> Play -> Result.

No pygame import here: the controller consumes already-decoded UI events
(ClickEvent, AIResultEvent) so the whole turn loop is unit-testable headless.
__main__ translates real pygame events into these and calls handle_*.
"""
from __future__ import annotations

import itertools
import queue
import threading
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from hexmcts.engine import GameState, HexConfig, Move
from hexmcts.experiments.players_factory import make_player

from .layout import Layout
from .player_protocol import Player
from .session import WALL_CONFIGS

DIFFICULTY_SIMS = {"easy": 100, "medium": 500, "hard": 2000}


def build_ui_player(ai_variant: str, difficulty: str) -> Player:
    """Build a real AI opponent for the given variant key and difficulty level."""
    return make_player(ai_variant, DIFFICULTY_SIMS[difficulty])


class Screen(Enum):
    MENU = auto()
    PLAY = auto()
    RESULT = auto()


@dataclass
class MenuForm:
    tester_id: str
    seed: int
    wall_config: str          # "A" | "B" | "C" | "D"
    human_player: int         # 1 or 2
    player: Player | None = None     # the AI opponent (built from variant if None)
    ai_variant: str = "uct"
    difficulty: str = "medium"


@dataclass(frozen=True)
class ClickEvent:
    pixel: tuple[float, float]


@dataclass(frozen=True)
class AIResultEvent:
    move: Move
    token: int                # matches the token from request_ai_move()
    error: str | None = None  # set if the worker's choose_move raised (move is unused then)


class GameController:
    """Owns the active GameState, the seeded RNG, timing, and screen flow."""

    def __init__(self) -> None:
        self.screen: Screen = Screen.MENU
        self.form: MenuForm | None = None
        self.state: GameState | None = None
        self.layout: Layout | None = None
        self.rng: np.random.Generator | None = None
        self.human_player: int = 1
        self.n_moves: int = 0
        self.elapsed_s: float = 0.0
        self._t_start: float | None = None
        self._ai_pending: bool = False
        self._tokens = itertools.count(1)
        self._cur_token: int = 0
        self.ai_error: str | None = None   # set if a worker's choose_move raised
        self.difficulty_rating: int = 0

    # --- Menu -> Play ---
    def start_game(self, form: MenuForm) -> None:
        n_walls = WALL_CONFIGS[form.wall_config]
        if form.player is None:
            form.player = build_ui_player(form.ai_variant, form.difficulty)
        self.form = form
        self.human_player = form.human_player
        self.state = GameState.new_game(HexConfig(size=9, n_walls=n_walls), seed=form.seed)
        self.layout = Layout(n=self.state.n)
        self.rng = np.random.default_rng(form.seed)
        form.player.reset()
        self.n_moves = 0
        self.elapsed_s = 0.0
        self._t_start = None
        self._ai_pending = False
        self._cur_token = 0
        self.ai_error = None
        self.difficulty_rating = 0
        self.screen = Screen.PLAY

    def is_human_turn(self) -> bool:
        return self.screen == Screen.PLAY and self.state.current_player == self.human_player

    def is_ai_turn(self) -> bool:
        return self.screen == Screen.PLAY and self.state.current_player != self.human_player

    @property
    def ai_pending(self) -> bool:
        return self._ai_pending

    # --- timing ---
    def _start_timer(self, now: float) -> None:
        if self._t_start is None:
            self._t_start = now

    def _tick_elapsed(self, now: float) -> None:
        if self._t_start is not None:
            self.elapsed_s = now - self._t_start

    # --- move application (shared) ---
    def _apply(self, move: Move, now: float) -> None:
        self._start_timer(now)
        self.state = self.state.apply(move)
        self.n_moves += 1
        self._tick_elapsed(now)
        if self.state.is_terminal():
            self.screen = Screen.RESULT

    # --- human input ---
    def handle_click(self, event: ClickEvent, now: float) -> None:
        if not self.is_human_turn():
            return
        move = self.layout.pixel_to_cell(event.pixel)
        if move is None:
            return
        if move not in self.state.legal_moves():
            return
        self._apply(move, now)

    # --- AI input ---
    def request_ai_move(self) -> int:
        """Mark an AI search as in flight and return its token.

        __main__ launches the worker thread with a clone() of self.state and
        this token; the worker posts AIResultEvent(move, token) back.
        """
        self._ai_pending = True
        self._cur_token = next(self._tokens)
        return self._cur_token

    def handle_ai_result(self, event: AIResultEvent, now: float) -> None:
        # Apply exactly once: ignore stale tokens and results when not pending.
        if not self._ai_pending or event.token != self._cur_token:
            return
        self._ai_pending = False
        if event.error is not None:
            # The worker's choose_move raised. Record it and stop driving the AI so the
            # event loop stays responsive instead of relaunching the failing search forever.
            self.ai_error = event.error
            return
        if not self.is_ai_turn():
            return
        self._apply(event.move, now)

    # --- Result -> Menu ---
    def back_to_menu(self) -> None:
        self.screen = Screen.MENU

    # --- Result transitions ---
    def play_again(self) -> None:
        """Restart with the same form: fresh state/RNG/player, n_moves 0, screen PLAY."""
        self.start_game(self.form)

    def new_game(self) -> None:
        """Return to the menu to configure a new game."""
        self.back_to_menu()

    def set_rating(self, value: int) -> None:
        """Set the human's difficulty rating, clamped to 1-5."""
        self.difficulty_rating = min(5, max(1, value))

    def finish_session_row(self) -> dict:
        """Build the CSV session row for the finished game from the active form/state."""
        from .session import build_session_row
        return build_session_row(
            state=self.state,
            tester_id=self.form.tester_id,
            seed=self.form.seed,
            wall_config=self.form.wall_config,
            ai_variant=self.form.ai_variant,
            human_player=self.form.human_player,
            n_moves=self.n_moves,
            game_time_s=self.elapsed_s,
            difficulty_rating=self.difficulty_rating,
        )


class AIWorker:
    """Runs Player.choose_move on a background thread against a cloned state.

    Only the resulting AIResultEvent(move, token) is posted back via `out`,
    so there is no shared mutable state and the determinism guarantee holds
    (one search at a time, single seeded RNG).
    """

    def __init__(
        self,
        *,
        player: Player,
        state: GameState,
        rng: np.random.Generator,
        token: int,
        out: queue.Queue[AIResultEvent],
    ) -> None:
        self._player = player
        self._state = state            # already a clone() supplied by caller
        self._rng = rng
        self._token = token
        self._out = out
        self._thread: threading.Thread | None = None

    def _work(self) -> None:
        # Always post exactly one event, even on failure, so the main loop never deadlocks
        # waiting on a result that never arrives.
        try:
            move = self._player.choose_move(self._state, self._rng)
            self._out.put(AIResultEvent(move=move, token=self._token))
        except Exception as exc:  # noqa: BLE001 - surface any player failure to the UI thread
            self._out.put(AIResultEvent(move=-1, token=self._token, error=repr(exc)))

    def run_async(self) -> None:
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
