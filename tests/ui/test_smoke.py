def test_ui_package_imports():
    import hexmcts.ui  # noqa: F401
    from hexmcts.ui import theme
    assert theme.WINDOW_W == 900
    assert theme.WINDOW_H == 800
    assert theme.HEX_SIZE > 0
