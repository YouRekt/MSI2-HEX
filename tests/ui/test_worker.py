import queue
import time

from hexmcts.engine import to_index
from hexmcts.ui.controller import (
    AIResultEvent,
    AIWorker,
    ClickEvent,
    GameController,
    MenuForm,
)


class SlowPlayer:
    name = "Slow"

    def __init__(self, move, delay=0.02):
        self.move = move
        self.delay = delay
        self.calls = 0

    def choose_move(self, state, rng):
        self.calls += 1
        time.sleep(self.delay)
        # respect legality so the move actually applies
        return self.move if self.move in state.legal_moves() else state.legal_moves()[0]

    def reset(self):
        self.calls = 0


def _play_one_human_move(c):
    move = to_index(0, 0, 9)
    c.handle_click(ClickEvent(c.layout.cell_to_pixel(move)), now=1.0)


class RaisingPlayer:
    name = "Raiser"

    def choose_move(self, state, rng):
        raise RuntimeError("boom")

    def reset(self):
        pass


def test_worker_exception_does_not_deadlock_and_sets_ai_error():
    # A player that raises must NOT freeze the loop: the worker posts an error event,
    # and the controller records ai_error and clears pending so the loop stays responsive.
    player = RaisingPlayer()
    c = GameController()
    c.start_game(MenuForm("t", seed=1, wall_config="A", human_player=1, player=player))
    _play_one_human_move(c)
    assert c.is_ai_turn()

    out: queue.Queue = queue.Queue()
    token = c.request_ai_move()
    worker = AIWorker(player=player, state=c.state.clone(), rng=c.rng, token=token, out=out)
    worker.run_async()
    evt = out.get(timeout=2.0)          # an event IS posted (no deadlock)
    worker.join()
    assert evt.error is not None
    assert evt.token == token

    c.handle_ai_result(evt, now=2.0)
    assert c.ai_error is not None        # error recorded
    assert c.ai_pending is False         # not stuck pending
    assert c.n_moves == 1                # nothing spuriously applied


def test_worker_posts_result_with_token():
    player = SlowPlayer(to_index(0, 8, 9))
    c = GameController()
    c.start_game(MenuForm("t", seed=1, wall_config="A", human_player=1, player=player))
    _play_one_human_move(c)
    assert c.is_ai_turn()

    out: queue.Queue = queue.Queue()
    token = c.request_ai_move()
    worker = AIWorker(player=player, state=c.state.clone(), rng=c.rng, token=token, out=out)
    worker.run_async()
    evt = out.get(timeout=2.0)
    worker.join()
    assert isinstance(evt, AIResultEvent)
    assert evt.token == token
    assert evt.move in c.state.legal_moves()


def test_worker_result_applied_exactly_once():
    player = SlowPlayer(to_index(0, 8, 9))
    c = GameController()
    c.start_game(MenuForm("t", seed=1, wall_config="A", human_player=1, player=player))
    _play_one_human_move(c)
    moves_before = c.n_moves

    out: queue.Queue = queue.Queue()
    token = c.request_ai_move()
    worker = AIWorker(player=player, state=c.state.clone(), rng=c.rng, token=token, out=out)
    worker.run_async()
    evt = out.get(timeout=2.0)
    worker.join()

    c.handle_ai_result(evt, now=2.0)
    c.handle_ai_result(evt, now=3.0)        # duplicate / stale -> ignored
    assert c.n_moves == moves_before + 1
    assert player.calls == 1


def test_state_handed_to_worker_is_a_clone():
    player = SlowPlayer(to_index(0, 8, 9))
    c = GameController()
    c.start_game(MenuForm("t", seed=1, wall_config="A", human_player=1, player=player))
    _play_one_human_move(c)
    live = c.state
    out: queue.Queue = queue.Queue()
    token = c.request_ai_move()
    clone = c.state.clone()
    worker = AIWorker(player=player, state=clone, rng=c.rng, token=token, out=out)
    worker.run_async()
    out.get(timeout=2.0)
    worker.join()
    # live state untouched until we explicitly apply
    assert live is c.state
    assert c.is_ai_turn()
