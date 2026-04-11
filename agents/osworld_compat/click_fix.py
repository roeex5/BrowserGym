"""
Mouse click actions with coordinate translation and optional elementFromPoint fix.

Coordinate systems
------------------
EVOCUA / OSWorld relative mode: model outputs (x, y) on a 0-999 grid, told the
screen is "1000×1000". Must be scaled to actual viewport pixels before clicking.

BrowserGym default viewport: 1280×720. The page's window.innerWidth/innerHeight
are read at click-time so any configured viewport size works automatically.

elementFromPoint vs page.mouse.click
-------------------------------------
BrowserGym captures screenshots at deviceScaleFactor > 1.0 and divides coordinates
back in map_coordinates() before calling page.mouse.click(). This division is
unreliable in headless configurations.

elementFromPoint(x, y) operates in CSS/viewport pixel space, bypassing the
deviceScaleFactor division entirely — recommended for WebArena-Verified (flat DOM).

page.mouse.click(x, y) is the direct Playwright path; Playwright handles
deviceScaleFactor internally, but BrowserGym's wrapping may still mangle coords.
Use this path only for comparison / debugging.

WorkArena (iframes): elementFromPoint stops at iframe boundaries; recursive frame
traversal is needed (see core/observation.py BID assignment for reference). Phase 3.
"""


def mouse_click(x: float, y: float, button: "Literal['left', 'middle', 'right']" = "left"):
    """
    Click at relative (0-999) coordinates using elementFromPoint.
    Translates from EVOCUA's 0-999 grid to actual viewport pixels, then resolves
    the element via document.elementFromPoint to bypass BrowserGym's
    deviceScaleFactor coordinate scaling bug.

    Examples:
        mouse_click(456, 123)
        mouse_click(56, 712)
    """
    dims = page.evaluate("() => [window.innerWidth, window.innerHeight]")
    px = x * dims[0] / 999
    py = y * dims[1] / 999
    # JS .click() dispatches a click event but does NOT set keyboard focus.
    # After clicking we also call .focus() on the nearest focusable ancestor so
    # that subsequent keyboard_type() calls land in the right element.
    page.evaluate(f"""
        (function() {{
            var el = document.elementFromPoint({px}, {py});
            if (!el) return;
            el.click();
            var focusable = el.closest('input, textarea, select, [contenteditable]') || el;
            if (focusable && focusable.focus) focusable.focus();
        }})()
    """)


def mouse_click_direct(x: float, y: float, button: "Literal['left', 'middle', 'right']" = "left"):
    """
    Click at relative (0-999) coordinates via page.mouse.click (no elementFromPoint).
    Use for comparison / debugging against the elementFromPoint path.

    Examples:
        mouse_click_direct(456, 123)
        mouse_click_direct(56, 712)
    """
    dims = page.evaluate("() => [window.innerWidth, window.innerHeight]")
    px = x * dims[0] / 999
    py = y * dims[1] / 999
    page.mouse.click(px, py)
