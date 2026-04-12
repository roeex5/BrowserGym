# Nova Act Runner — Known Issues & Pending Fixes

## 1. `ActInvalidModelGenerationError` — recoverable answers being discarded

**What happens:** Nova Act's model returns a structured answer (e.g. a JSON object or list) but
the SDK rejects it because the output schema requires `type: string`. The exception is raised
before the response reaches our code, so the task is recorded as an error with reward=0.

**Examples from shopping run:**
- `Result '["Rachel", "T. Gannon"]' did not match expected schema '{'type': 'string'}'` — correct reviewer names, wrong type
- `Result '{"min": 9.27, "max": 21.07}' did not match expected schema '{'type': 'string'}'` — correct price range, wrong type
- `Result '["Memory Card Came Defective", ...]' did not match expected schema '{'type': 'string'}'` — correct review titles, wrong type

**Impact:** 9 tasks (so far) in the shopping run lost to this alone. These are tasks where Nova
Act found the right answer but the SDK rejected the format.

**Fix:** Catch `ActInvalidModelGenerationError` and extract the answer from the error message.
The structured result is always in the `message` field as `Result '<value>'`.

```python
# In run_one(), inside the except Exception block, before the generic handler:
try:
    from nova_act.types.act_errors import ActInvalidModelGenerationError as _SchemaErr
    if isinstance(exc, _SchemaErr):
        # Extract the result value from the error message: Result '<value>'
        import re
        m = re.search(r"Result '(.+)' did not match", str(exc), re.DOTALL)
        if m:
            raw_value = m.group(1)
            # Try to parse as JSON for cleaner formatting
            try:
                parsed = json.loads(raw_value)
                # For lists, join as comma-separated; for dicts, stringify
                if isinstance(parsed, list):
                    nova_response = ", ".join(str(x) for x in parsed)
                else:
                    nova_response = str(parsed)
            except json.JSONDecodeError:
                nova_response = raw_value
            agent_response_raw = _build_agent_response(task_obj, nova_response)
            # Still evaluate — the answer may be correct
            # ... (run evaluator with the extracted answer)
except ImportError:
    pass
```

Note: To actually evaluate, we'd need to stop tracing and call the evaluator inside this
handler — which means restructuring the try/except. Alternatively, use `nova.act()` instead
of `nova.act_get()` to avoid the schema enforcement entirely, then call
`result.response` on whatever comes back.

---

## 2. Zero-reward completions — retrieve tasks likely failing on answer format

**What happens:** Nova Act runs the task, returns a response, no exception is raised, but the
evaluator scores 0. Many of these are retrieve tasks asking for computed/aggregated answers.

**Examples:**
- `task=141`: "Return how much I spent on food-related shopping during March 2023" (steps=19)
- `task=143`: "Return how much I spent on home decoration shopping during January 29, 2023" (steps=6)
- `task=144`: "Return how much I spent on food shopping from January 15 to January 31 2023" (steps=24)
- `task=165`: "Get all review titles with 2 stars or below for the product on the current page" (steps=2)
- `task=225`: "Return the titles for reviews with 3 stars or below for brush from sephora" (steps=7)
- `task=231`: "Get the order number of my most recent cancelled order" (steps=3)

**Hypothesis:** These are retrieve tasks where the answer requires:
(a) logged-in account data (spending history, order numbers), or
(b) aggregation across multiple pages.

For (a): login may be working but Nova Act may not be navigating to the right account pages.
For (b): Nova Act may be getting a partial answer.

Our `_build_agent_response()` wraps the answer as `{"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [answer]}`. The evaluator then checks if the retrieved_data matches the ground truth. If Nova Act returns a dollar amount as `"$12.34"` but the evaluator expects `"12.34"`, it would score 0.

**Fix ideas:**
- Strip `$` and currency symbols from Nova Act's responses before wrapping
- For multi-value retrieves (lists), split on commas/newlines and pass as array instead of single string
- Check what format the ground truth uses by inspecting `task_obj.evals`

---

## 3. `ActAgentFailed` on login-required tasks — fixed but worth monitoring

The pre-fix run had 8 `ActAgentFailed` errors due to broken login (Playwright `get_by_label`
was using ARIA labels that didn't match Magento's form). Fixed by switching to CSS selectors
(`#email`, `#pass`). The re-run of those tasks is scheduled automatically after the main run.

Login selectors used:
- **shopping**: `#email` / `#pass` (Magento 2)
- **shopping_admin**: `#username` / `#login`
- **reddit**: `input[name='username']` / `input[name='password']`
- **gitlab**: `#user_login` / `#user_password`

These have only been verified for shopping. The others need smoke-testing before the full runs.
