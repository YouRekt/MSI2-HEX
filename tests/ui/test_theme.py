from hexmcts.ui import theme


def _is_rgb(c):
    return (
        isinstance(c, tuple)
        and len(c) in (3, 4)
        and all(isinstance(v, int) and 0 <= v <= 255 for v in c)
    )


def test_palette_constants_exist_and_are_valid_colors():
    for name in ("BG", "PANEL", "CELL_FILL", "CELL_FILL_ALT", "HEX_BORDER", "WALL",
                 "P1_COLOR", "P2_COLOR", "P1_GLOW", "P2_GLOW", "HIGHLIGHT", "TEXT",
                 "TEXT_DIM", "ACCENT"):
        assert _is_rgb(getattr(theme, name)), name
    assert len(theme.DIM_OVERLAY) == 4


def test_player_color_maps_to_palette():
    assert theme.player_color(1) == theme.P1_COLOR
    assert theme.player_color(2) == theme.P2_COLOR


def test_font_sizes_and_widget_metrics():
    assert theme.FONT_H1 > theme.FONT_BODY >= theme.FONT_SMALL > 0
    assert theme.BTN_RADIUS >= 0
    assert theme.BTN_PAD > 0
