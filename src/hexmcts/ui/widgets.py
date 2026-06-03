"""Headless UI widget model — pure dataclasses, no pygame dependency.

Widgets hold their own mutable state and accept already-decoded input:
pixel coordinates as ``(px, py)`` tuples and key names as plain strings.
This makes them unit-testable without a display or pygame installation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Button:
    """A rectangular button with a label and a logical key name."""

    rect: tuple[int, int, int, int]  # (x, y, w, h)
    label: str
    key: str

    def hit(self, pos: tuple[int, int]) -> bool:
        """Return True iff *pos* falls inside the button rectangle."""
        px, py = pos
        x, y, w, h = self.rect
        return x <= px < x + w and y <= py < y + h


@dataclass
class SegmentedControl:
    """A horizontal strip divided into equal-width segments.

    Clicking a segment selects it; clicks outside the rect leave the
    current selection unchanged.
    """

    rect: tuple[int, int, int, int]  # (x, y, w, h)
    options: list[str]
    index: int = 0

    def click(self, pos: tuple[int, int]) -> int:
        """Handle a click at *pos*.

        If *pos* is inside the rect, update ``index`` to the segment
        under the click and return the new index.  Otherwise return
        the current ``index`` unchanged.
        """
        px, py = pos
        x, y, w, h = self.rect
        if not (x <= px < x + w and y <= py < y + h):
            return self.index
        segment_w = w / len(self.options)
        idx = int((px - x) / segment_w)
        self.index = min(len(self.options) - 1, max(0, idx))
        return self.index


@dataclass
class StarRating:
    """A 5-star rating widget.

    The widget spans ``rect`` horizontally; each star occupies an equal
    fifth of the width.  Clicks outside the rect leave ``value``
    unchanged.  ``clamped()`` always returns a value in ``[0, 5]``.
    """

    rect: tuple[int, int, int, int]  # (x, y, w, h)
    value: int = 0

    def click(self, pos: tuple[int, int]) -> int:
        """Handle a click at *pos*, returning the (possibly updated) value."""
        px, py = pos
        x, y, w, h = self.rect
        if not (x <= px < x + w and y <= py < y + h):
            return self.value
        star_w = w / 5
        self.value = min(5, max(1, int((px - x) / star_w) + 1))
        return self.value

    def clamped(self) -> int:
        """Return ``value`` clamped to ``[0, 5]``."""
        return min(5, max(0, self.value))


@dataclass
class TextField:
    """A single-line text input widget.

    Accepts key names produced by a UI layer (e.g. ``"a"``, ``"backspace"``).
    When *digits_only* is ``True``, non-digit characters are silently
    discarded.
    """

    rect: tuple[int, int, int, int]  # (x, y, w, h)
    text: str = ""
    digits_only: bool = False

    def key(self, k: str) -> None:
        """Process a single key event named *k*."""
        if k == "backspace":
            self.text = self.text[:-1]
        elif len(k) == 1:
            if self.digits_only and not k.isdigit():
                return
            self.text += k
