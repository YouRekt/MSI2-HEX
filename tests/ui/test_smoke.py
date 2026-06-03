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
