"""MolmoWeb-specific BrowserGym action function.

BrowserGym injects `page`, `send_message_to_user`, and
`report_infeasible_instructions` into the execution namespace at runtime
(same mechanism as click_fix.py). All other imports must be inside the
function body.

Coordinate system: MolmoWeb outputs x/y as percentages 0–100. Converted to
CSS pixel coordinates at execution time via window.innerWidth/innerHeight.
"""


def molmoweb_act(action_json_str: str):
    """Execute a MolmoWeb model action from its raw JSON output string.

    Accepts the full model response, e.g.:
        '{"thought": "click the button", "action": {"name": "click", "x": 50.0, "y": 30.0}}'
    or a bare action dict:
        '{"name": "click", "x": 50.0, "y": 30.0}'

    Coordinates are percentages (0-100); converted to viewport pixels at
    execution time using window.innerWidth / window.innerHeight.

    Examples:
        molmoweb_act('{"action": {"name": "click", "x": 50.0, "y": 30.0}}')
        molmoweb_act('{"action": {"name": "send_msg_to_user", "msg": "42"}}')

    Runtime context (injected by BrowserGym's exec namespace, same as click_fix.py):
        page: playwright.sync_api.Page
        send_message_to_user: callable
        report_infeasible_instructions: callable
    """
    import json as _json
    import time as _time

    ALLOWED_KEYS = {
        "enter": "Enter",
        "escape": "Escape",
        "backspace": "Backspace",
        "tab": "Tab",
        "arrowup": "ArrowUp",
        "arrowdown": "ArrowDown",
        "arrowleft": "ArrowLeft",
        "arrowright": "ArrowRight",
        "controlormeta+a": "ControlOrMeta+a",
        "controlormeta+c": "ControlOrMeta+c",
        "controlormeta+v": "ControlOrMeta+v",
        "f5": "F5",
    }

    obj = None
    for attempt in (action_json_str, '{"thought": "' + action_json_str):
        try:
            obj = _json.loads(attempt)
            break
        except Exception:
            continue
    if obj is None:
        report_infeasible_instructions(
            f"molmoweb_act: could not parse JSON: {action_json_str[:200]}"
        )
        return

    if not isinstance(obj, dict):
        report_infeasible_instructions(
            f"molmoweb_act: expected JSON object, got: {type(obj).__name__}"
        )
        return
    # Handle wrapper format: {"thought": "...", "action": {...}}
    action = obj.get("action", obj)
    if not isinstance(action, dict):
        report_infeasible_instructions(
            f"molmoweb_act: unexpected action format: {action}"
        )
        return

    name = action.get("name", "noop")

    # Coordinate helpers — read viewport once per action
    def _dims():
        d = page.evaluate("() => [window.innerWidth, window.innerHeight]")
        return float(d[0]), float(d[1])

    def _cx(pct, w):
        return max(1.0, min(float(pct) / 100.0 * w, w - 2.0))

    def _cy(pct, h):
        return max(1.0, min(float(pct) / 100.0 * h, h - 2.0))

    def _dx(pct, w):
        return float(pct) / 100.0 * w

    def _dy(pct, h):
        return float(pct) / 100.0 * h

    # Uses page.mouse.click (not elementFromPoint) intentionally: MolmoWeb runs at
    # 1280×720 with deviceScaleFactor=1, so BrowserGym's coordinate scaling bug
    # does not apply. This mirrors MolmoWeb's own action_executor.py.
    if name in ("click", "dblclick", "mouse_click"):
        w, h = _dims()
        x = _cx(action.get("x", 0), w)
        y = _cy(action.get("y", 0), h)
        btn = action.get("button", "left")
        if name == "dblclick":
            page.mouse.dblclick(x, y)
        else:
            page.mouse.click(x, y, button=btn)
        _time.sleep(1)

    elif name == "scroll":
        w, h = _dims()
        page.mouse.wheel(
            _dx(action.get("delta_x", 0), w),
            _dy(action.get("delta_y", 0), h),
        )

    elif name == "scroll_at":
        w, h = _dims()
        page.mouse.move(
            _cx(action.get("x", 0), w),
            _cy(action.get("y", 0), h),
        )
        page.mouse.wheel(
            _dx(action.get("delta_x", 0), w),
            _dy(action.get("delta_y", 0), h),
        )

    elif name in ("type", "keyboard_type"):
        page.keyboard.type(action.get("text", ""))

    elif name in ("keypress", "keyboard_press"):
        key = action.get("key", "")
        mapped = ALLOWED_KEYS.get(key.lower())
        if mapped:
            page.keyboard.press(mapped)
            _time.sleep(1)
        else:
            report_infeasible_instructions(f"molmoweb_act: unsupported key: {key!r}")

    elif name == "goto":
        page.goto(
            action.get("url", ""),
            wait_until="domcontentloaded",
            timeout=60000,
        )

    elif name == "send_msg_to_user":
        msg = action.get("msg", "")
        # Guard against JSON-schema leakage: model sometimes outputs the full
        # Pydantic schema dict (contains "$defs") instead of a plain answer.
        # The model also wraps the answer in a nested dict like:
        #   {"$type": "send_msg_to_user", "msg": "[ANSWER] Rachel"}
        # In that case, recursively unwrap the "msg" key to get the actual string.
        depth = 0
        while isinstance(msg, dict) and depth < 5:
            if "$defs" in msg:
                # Pure schema leak — no answer to extract
                report_infeasible_instructions(
                    f"molmoweb_act: send_msg_to_user received a schema dict: {str(msg)[:200]}"
                )
                return
            if "msg" in msg:
                msg = msg["msg"]
                depth += 1
            else:
                # Dict with no "msg" key and no "$defs" — can't extract answer
                report_infeasible_instructions(
                    f"molmoweb_act: send_msg_to_user received an unrecognised dict: {str(msg)[:200]}"
                )
                return
        if isinstance(msg, dict):
            report_infeasible_instructions(
                f"molmoweb_act: send_msg_to_user msg still a dict after unwrapping: {str(msg)[:200]}"
            )
            return
        send_message_to_user(str(msg))

    elif name == "report_infeasible":
        report_infeasible_instructions(
            action.get("infeasibility_reason", "Task infeasible")
        )

    elif name == "noop":
        page.wait_for_timeout(5000)

    elif name == "browser_nav":
        nav = action.get("nav_type", "go_back")
        if nav == "go_back":
            page.go_back(timeout=30000)
        elif nav == "new_tab":
            page.context.new_page()
        else:
            report_infeasible_instructions(f"molmoweb_act: unsupported nav_type: {nav!r}")

    else:
        report_infeasible_instructions(f"molmoweb_act: unsupported action: {name!r}")
