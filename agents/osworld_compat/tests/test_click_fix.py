import inspect
from unittest.mock import MagicMock, call

from click_fix import mouse_click, mouse_click_direct


def _make_mock_page(viewport_w=1280, viewport_h=720):
    """Return a mock page whose evaluate() handles the viewport query."""
    mock_page = MagicMock()
    # First evaluate call returns viewport dims; subsequent calls are the actual click
    mock_page.evaluate.side_effect = [
        [viewport_w, viewport_h],  # window.innerWidth/Height query
        None,                      # elementFromPoint click (or ignored for direct path)
    ]
    return mock_page


def _exec_click(fn, x, y, viewport_w=1280, viewport_h=720):
    """Exec the function source with a mock page and return the mock."""
    mock_page = _make_mock_page(viewport_w, viewport_h)
    exec_globals = {"page": mock_page, "demo_mode": "off", "retry_with_force": False}
    exec(inspect.getsource(fn) + f"\n{fn.__name__}({x}, {y})", exec_globals)
    return mock_page


def test_mouse_click_uses_element_from_point():
    """mouse_click calls page.evaluate with elementFromPoint (not page.mouse.click)."""
    mock_page = _exec_click(mouse_click, 456.0, 123.0)
    calls = [str(c) for c in mock_page.evaluate.call_args_list]
    assert any("elementFromPoint" in c for c in calls)
    mock_page.mouse.click.assert_not_called()


def test_mouse_click_translates_coordinates():
    """mouse_click scales 0–999 coords to viewport pixels before clicking."""
    # Input (500, 500) on 1280×720 → (640.64, 360.36)
    mock_page = _exec_click(mouse_click, 500.0, 500.0, viewport_w=1280, viewport_h=720)
    efp_call = str(mock_page.evaluate.call_args_list[-1])
    # Verify the scaled values appear (approximately 640, 360)
    assert "640" in efp_call
    assert "360" in efp_call


def test_mouse_click_does_not_call_raw_playwright_click():
    """mouse_click must not fall through to page.mouse.click."""
    mock_page = _exec_click(mouse_click, 100.0, 200.0)
    mock_page.mouse.click.assert_not_called()


def test_mouse_click_direct_uses_mouse_click():
    """mouse_click_direct calls page.mouse.click (not elementFromPoint)."""
    mock_page = MagicMock()
    mock_page.evaluate.return_value = [1280, 720]
    exec_globals = {"page": mock_page, "demo_mode": "off", "retry_with_force": False}
    exec(inspect.getsource(mouse_click_direct) + "\nmouse_click_direct(500.0, 500.0)", exec_globals)
    mock_page.mouse.click.assert_called_once()
    # evaluate was called only for the viewport query, not for elementFromPoint
    assert all("elementFromPoint" not in str(c) for c in mock_page.evaluate.call_args_list)


def test_mouse_click_direct_translates_coordinates():
    """mouse_click_direct also scales 0–999 to viewport pixels."""
    mock_page = MagicMock()
    mock_page.evaluate.return_value = [1280, 720]
    exec_globals = {"page": mock_page, "demo_mode": "off", "retry_with_force": False}
    exec(inspect.getsource(mouse_click_direct) + "\nmouse_click_direct(0.0, 0.0)", exec_globals)
    args = mock_page.mouse.click.call_args[0]
    assert args[0] == 0.0 and args[1] == 0.0  # (0,0) stays (0,0)


def test_mouse_click_docstring_has_examples():
    """BrowserGym's action parser reads examples from docstrings to register the action."""
    assert "Examples:" in mouse_click.__doc__
    assert "mouse_click(" in mouse_click.__doc__


def test_mouse_click_direct_docstring_has_examples():
    assert "Examples:" in mouse_click_direct.__doc__
    assert "mouse_click_direct(" in mouse_click_direct.__doc__
