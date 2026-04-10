"""
Replacement mouse_click using document.elementFromPoint().

BrowserGym captures screenshots at deviceScaleFactor > 1.0 and divides coordinates
back in map_coordinates() before calling page.mouse.click(). This division is
unreliable in headless configurations. elementFromPoint() operates in the browser's
own coordinate space, bypassing the division entirely.

Scope: WebArena-Verified (flat DOM) — works cleanly.
WorkArena (iframes): elementFromPoint stops at iframe boundaries; recursive frame
traversal is needed (see core/observation.py BID assignment for reference). Leave
for Phase 3.
"""

from typing import Literal


def mouse_click(x: float, y: float, button: "Literal['left', 'middle', 'right']" = "left"):
    """
    Click the element at the given screenshot coordinates via elementFromPoint.
    Bypasses BrowserGym's deviceScaleFactor coordinate scaling bug.

    Examples:
        mouse_click(456, 123)
        mouse_click(56, 712)
    """
    page.evaluate(f"document.elementFromPoint({x}, {y}).click()")
