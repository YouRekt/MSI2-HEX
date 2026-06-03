"""Headless test setup: force the dummy SDL driver before pygame is ever imported."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
