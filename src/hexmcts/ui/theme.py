"""Pixel + colour constants for the Hex UI — dark-neon palette.

[PRODUCT] All values here are PM-vetoable. No game logic or hex geometry lives here.
"""
from __future__ import annotations

# --- window ---
WINDOW_W = 900
WINDOW_H = 800
FPS = 60

# --- board pixel geometry ---
HEX_SIZE = 34.0          # circumradius "s" used in the axial->pixel formulas
BOARD_MARGIN = 40.0      # min gap from window edge to board bounding box
STONE_INSET = 0.62       # stone radius as fraction of HEX_SIZE
HEX_BORDER_W = 1         # thin per-hex border
WALL_W = 7               # thick wall segment
GOAL_BORDER_W = 6        # tinted player-goal board edges
HIGHLIGHT_W = 3

# --- dark-neon palette (R,G,B) ---
BG = (18, 20, 28)
PANEL = (28, 32, 44)
CELL_FILL = (40, 46, 60)
CELL_FILL_ALT = (46, 52, 68)
HEX_BORDER = (70, 78, 98)
WALL = (240, 180, 40)             # amber
P1_COLOR = (40, 220, 235)         # neon cyan  — P1 VERTICAL connects top↔bottom
P2_COLOR = (235, 55, 180)         # neon magenta — P2 HORIZONTAL connects left↔right
P1_GLOW = (40, 220, 235)          # same hue; alpha handled at draw time
P2_GLOW = (235, 55, 180)
HIGHLIGHT = (255, 235, 120)
LEGAL_TINT = (60, 68, 88)
DIM_OVERLAY = (0, 0, 0, 170)      # terminal-state dimming (RGBA)
WIN_CHAIN = (255, 255, 255)
TEXT = (235, 238, 245)
TEXT_DIM = (150, 158, 175)
ACCENT = (120, 140, 255)
SPINNER = (150, 158, 175)

# --- typography ---
FONT_H1 = 42
FONT_BODY = 24
FONT_SMALL = 18

# --- widget metrics ---
BTN_RADIUS = 8
BTN_PAD = 12


def player_color(player: int) -> tuple[int, int, int]:
    return P1_COLOR if player == 1 else P2_COLOR
