import inspect
from unittest.mock import MagicMock

from click_fix import mouse_click


def test_mouse_click_uses_element_from_point():
    """When exec'd with a mock page, mouse_click should call page.evaluate with elementFromPoint."""
    mock_page = MagicMock()
    exec_globals = {
        "page": mock_page,
        "demo_mode": "off",
        "retry_with_force": False,
    }
    exec(inspect.getsource(mouse_click) + "\nmouse_click(456.0, 123.0)", exec_globals)

    mock_page.evaluate.assert_called_once()
    call_arg = mock_page.evaluate.call_args[0][0]
    assert "elementFromPoint" in call_arg
    assert "456" in call_arg
    assert "123" in call_arg


def test_mouse_click_does_not_call_raw_playwright_click():
    """Must not fall through to page.mouse.click (the buggy path)."""
    mock_page = MagicMock()
    exec_globals = {
        "page": mock_page,
        "demo_mode": "off",
        "retry_with_force": False,
    }
    exec(inspect.getsource(mouse_click) + "\nmouse_click(100.0, 200.0)", exec_globals)

    mock_page.mouse.click.assert_not_called()


def test_mouse_click_docstring_has_examples():
    """BrowserGym's action parser reads examples from docstrings to register the action."""
    assert "Examples:" in mouse_click.__doc__
    assert "mouse_click(" in mouse_click.__doc__
