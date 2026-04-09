# OSWorld-Compatible Agent — Design Notes

See the full implementation plan at [docs/superpowers/plans/2026-04-09-osworld-compat-agent.md](../superpowers/plans/2026-04-09-osworld-compat-agent.md)

## Architecture Summary

**Why BrowserGym-centric:** `browsergym-webarena-verified` already wraps the webarena-verified eval oracle. Building here means the agent runs on any BrowserGym benchmark (MiniWoB, WorkArena, VisualWebArena) by changing only `task_name`.

**Three phases (separate plans per phase):**

1. **Phase 1** (this plan): OSWorld-compatible agent — screenshot + AXTree + coordinate actions
2. **Phase 2**: Privileged RL reward — `StepRewardEvaluator` scoring partial HAR traces mid-trajectory
3. **Phase 3**: Multi-benchmark — WorkArena iframe fix, VisualWebArena

**OSWorld portability guarantee:** Agent predicts `(x, y)` from screenshot. Identical to OSWorld's `PromptAgent`. Only execution layer differs (CDP `elementFromPoint` vs PyAutoGUI). Model weights and prompts transfer without change.

**Key known issue:** BrowserGym's `map_coordinates()` divides VLM coordinates by `deviceScaleFactor` — unreliable in headless mode. Fix: `document.elementFromPoint(x, y).click()` via CDP. See `click_fix.py` and `.tmp/point_bug.txt` (in the webarena-verified sibling repo) for full analysis.
