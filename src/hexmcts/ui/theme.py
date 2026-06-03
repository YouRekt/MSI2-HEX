"""Pixel + color constants for the Hex UI.

[PRODUCT] All values here are PM-vetoable placeholders (palette, window size,
hex size, line widths). No game logic and no hex geometry lives here.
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

# --- colors (R,G,B) [PRODUCT placeholder palette] ---
BG = (245, 245, 242)
CELL_FILL = (224, 224, 220)
HEX_BORDER = (120, 120, 120)
WALL = (30, 30, 30)
P1_COLOR = (40, 90, 210)        # P1 VERTICAL = blue
P2_COLOR = (210, 55, 55)        # P2 HORIZONTAL = red
HIGHLIGHT = (255, 215, 0)       # legal-cell hover
LEGAL_TINT = (255, 245, 200)    # optional faint all-legal tint
DIM_OVERLAY = (0, 0, 0, 140)    # terminal-state dimming (RGBA)
WIN_CHAIN = (255, 255, 255)     # winning-chain outline
TEXT = (20, 20, 20)
SPINNER = (90, 90, 90)


def player_color(player: int) -> tuple[int, int, int]:
    return P1_COLOR if player == 1 else P2_COLOR
