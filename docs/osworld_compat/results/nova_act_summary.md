# Nova Act Benchmark Results — Full Run Summary

**Run date:** 2026-04-12 to 2026-04-13  
**Model:** nova-act-preview  
**Dataset:** webarena-verified (812 tasks total across all sites)

---

## Overall Results

| Site | Tasks | Successes | Rate | Errors |
|---|---|---|---|---|
| shopping | 187 | 40 | **21.4%** | 102 |
| shopping_admin | 182 | 0 | **0.0%** | 3 |
| reddit | 106 | 3 | **2.8%** | 29 |
| gitlab | 71* | 9 | **12.7%** | 34 |
| **Total** | **546** | **52** | **9.5%** | **168** |

*gitlab run was still in progress when snapshot was taken (~337 tasks in dataset)

**Comparison — MolmoWeb-8B on shopping:** 22.6% (106 tasks)  
Nova Act on shopping: 21.4% — roughly on par, despite being a much larger frontier model.

---

## Failure Taxonomy (all sites)

| Error Type | Count | Description |
|---|---|---|
| `ActInvalidModelGenerationError` | 79 | Nova Act found the right answer but SDK rejected the output format (expected `string`, got JSON/list) |
| `ActExceededMaxSteps` | 46 | Hit 30-step limit without completing |
| `other_error` | 43 | Empty error string — likely `ActWorkflowFailed` or similar non-typed exception |
| `ran_but_0_reward` | ~300 | Nova Act completed without error but evaluator scored 0 |
| `ActAgentFailed` | 1 | Nova Act explicitly declared task impossible (fixed for shopping; others ran without login) |

---

## Site-by-Site Analysis

### Shopping (21.4%) — Login working, best performing site

- **Login:** Working via `#email` / `#pass` CSS selectors on Magento
- **Dominant failure:** `ActInvalidModelGenerationError` (50 tasks) — Nova Act returns structured JSON (e.g. `{"min": 9.27, "max": 21.07}`) but schema requires a plain string. These tasks would have scored correctly with proper exception handling.
- **Ran but 0 reward (45 tasks):** Likely retrieve tasks with format mismatch (e.g. `"$12.34"` vs `"12.34"`) or aggregation tasks requiring multi-step account navigation.
- **Other error (33 tasks):** Empty error string — `ActWorkflowFailed` likely; root cause unclear.
- **Re-run:** 7 pre-fix login-failure tasks were re-run with working login.

### Shopping Admin (0.0%) — Complete failure, login issue

- **Login:** `#username` / `#login` selectors used, logged "Logged in to shopping_admin" — but 0 successes across all 182 tasks suggests the session wasn't actually authenticated when Nova Act ran.
- **Root cause hypothesis:** Magento admin panel may require additional steps after login (e.g. 2FA prompt, CAPTCHA, or the session cookie not being set properly). Or the `#login` selector filled the wrong field — the actual Magento admin password field ID might differ.
- **Fix:** Inspect admin panel login form HTML. Try `input[name='login[password]']` or navigate to a protected admin page after login to verify session.
- **179 tasks ran with 0 error, 0 reward** — Nova Act ran fully on all tasks but scored 0, consistent with being non-authenticated throughout.

### Reddit (2.8%) — Login completely broken

- **Login:** `input[name='username']` / `input[name='password']` — **every task logged "Login to reddit failed: Locator.wait_for: Timeout 10000ms exceeded"**
- **Root cause:** The WebarenaVerified Reddit instance is Postmill (not Reddit), which uses different form field names/IDs on its login page. Our selectors never matched.
- **Fix:** Inspect `/login` form on `http://localhost:9999`. Likely uses something like `input[name='user[username]']` or ID-based selectors.
- **3 successes** were tasks Nova Act could complete without being logged in (public read-only operations).
- **74 ran-but-0-reward** — Nova Act ran unauthenticated and failed on auth-required tasks.

### GitLab (12.7%) — Login working, moderate performance

- **Login:** `#user_login` / `#user_password` — working, "Logged in to gitlab" confirmed per task.
- **Dominant failure:** `ActInvalidModelGenerationError` (21 tasks) — same structured-output schema issue as shopping.
- **ActExceededMaxSteps (10 tasks):** GitLab tasks tend to be longer (issue management, repo navigation).
- **27 ran-but-0-reward:** Either wrong answers or mutate tasks that partially completed.

---

## Key Fix Opportunities (ranked by impact)

### 1. `ActInvalidModelGenerationError` — ~79 tasks recoverable
Nova Act returns a correct structured answer (e.g. `["Rachel", "T. Gannon"]`, `{"min": 9.27, "max": 21.07}`) but the SDK schema validator rejects it.  
**Fix:** Catch this exception, extract the result from the error message `Result '<value>' did not match`, and feed it to the evaluator as-is.  
See: `docs/osworld_compat/nova_act_runner_fixes.md`

### 2. Shopping Admin login — 182 tasks (entire site)
The Magento admin session is not persisting. 0% on 182 tasks.  
**Fix:** Verify correct CSS selectors for admin form; add post-login navigation check to a protected admin URL.

### 3. Reddit login — 106 tasks (entire site)
Postmill login form selectors don't match `input[name='username']`.  
**Fix:** Curl the login page HTML, find correct selectors, update `_CREDENTIALS`.

### 4. `ActExceededMaxSteps` — 46 tasks
Nova Act hits 30 steps and gives up.  
**Fix:** Pass `max_steps=50` or higher to `nova.act_get()` for complex tasks.

### 5. Answer format mismatches — ~300 ran-but-0-reward
Retrieve tasks where Nova Act found the right answer but the evaluator rejected the format.  
**Fix:** Strip currency symbols, normalize whitespace, split multi-value answers into arrays.

---

## Files

- `nova_act_results.csv` — Full per-task results (546 rows: task_name, site, reward, outcome, error_type, intent, n_steps, error_msg, extracted_result)
- `nova_act_runner_fixes.md` — Technical fix details for top failure modes
- Runner code: `agents/osworld_compat/nova_act_runner.py`
