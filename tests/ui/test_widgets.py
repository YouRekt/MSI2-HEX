from hexmcts.ui.widgets import Button, SegmentedControl, StarRating, TextField


def test_button_hit():
    b = Button(rect=(10, 10, 100, 40), label="Start", key="start")
    assert b.hit((20, 20)) is True
    assert b.hit((200, 20)) is False
    assert b.hit((20, 200)) is False


def test_segmented_control_click_selects_segment_by_x():
    sc = SegmentedControl(rect=(0, 0, 300, 40), options=["a", "b", "c"], index=0)
    assert sc.click((10, 20)) == 0     # first third
    assert sc.click((150, 20)) == 1    # middle third
    assert sc.click((290, 20)) == 2    # last third
    assert sc.index == 2               # click updates index
    assert sc.click((10, 200)) == 2    # outside y -> unchanged


def test_segmented_control_outside_x_unchanged():
    sc = SegmentedControl(rect=(0, 0, 300, 40), options=["a", "b"], index=1)
    assert sc.click((-50, 20)) == 1
    assert sc.click((9999, 20)) == 1


def test_star_rating_sets_value_by_x_and_clamps():
    sr = StarRating(rect=(0, 0, 250, 50), value=0)   # 5 stars across width 250 -> 50px each
    assert sr.click((10, 25)) == 1
    assert sr.click((240, 25)) == 5
    assert sr.value == 5
    assert sr.click((10, 500)) == 5                  # outside y -> unchanged
    sr.value = 99
    assert sr.clamped() == 5
    sr.value = -3
    assert sr.clamped() == 0


def test_text_field_typing_and_backspace():
    tf = TextField(rect=(0, 0, 200, 30), text="")
    tf.key("a")
    tf.key("b")
    tf.key("1")
    assert tf.text == "ab1"
    tf.key("backspace")
    assert tf.text == "ab"


def test_text_field_digits_only_filters_nondigits():
    tf = TextField(rect=(0, 0, 200, 30), text="", digits_only=True)
    tf.key("4")
    tf.key("x")
    tf.key("2")
    assert tf.text == "42"
