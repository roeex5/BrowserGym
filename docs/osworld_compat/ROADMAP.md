# RL Training Roadmap — BrowserGym / OSWorld-Compat Agent

## Goal

Train an OSWorld-compatible web agent via RL on WebArena-Verified tasks, using
the same model weights and coordinate-action interface as OSWorld so trajectories
transfer bidirectionally.

## Completed

**Phase 1 — Agent infrastructure**
- `OsworldCompatAgent` base class (screenshot + AXTree + 0-999 coordinate actions)
- `ClaudeOsworldAgent` (Anthropic API backend)
- `VLLMOsworldAgent` (OpenAI-compatible backend — vLLM, TRL, direct model.generate)
- `click_fix.py`: 0-999 → viewport pixel translation + optional elementFromPoint fix
- CLI runner (`run.py`) with `--backend {claude,vllm}` and `--no_efp` flag
- Smoke tested end-to-end: openended task + webarena_verified task (full loop, reward scored)
- Storage symlinks: `benchmark_results/` → `/mnt/data/roee/benchmark_results/browsergym`
                    `train_runs/` → `/mnt/data/roee/train_runs/browsergym`

---

## Phase 4a — Minimal Offline RL Loop  ← NEXT

**Do this before Phase 2.** Get the training machinery working with terminal binary
reward first. This validates gradient flow, checkpointing, and the data pipeline
before adding reward complexity.

**Why offline first:**
- Aligns with the existing OSWorld offline training pipeline (same pattern)
- Decouple trajectory collection from training — easier to debug each independently
- Browser steps are slow (~1-3s each); GPU is the bottleneck, not sample collection
- Can replay / inspect trajectories without re-running the environment

**Components:**
1. **Trajectory collector** — run N episodes, serialize (messages, action, reward) tuples
   to disk. The `_call_llm` seam in `VLLMOsworldAgent` is already compatible with
   direct `model.generate()` — only transport changes for the training loop.
2. **Reward signal** — terminal binary reward from webarena-verified HAR oracle
   (already collected by BrowserGym's experiment loop, saved in `summary_info.json`).
3. **Training loop** — TRL/GRPO or custom PPO on the collected trajectories.
   Model updates → save checkpoint → redeploy to vLLM → repeat.
4. **Evaluation harness** — run a fixed eval set after each training round,
   track `cum_reward` over time.

**Storage:** `train_runs/` symlink → `/mnt/data/roee/train_runs/browsergym`

---

## Phase 2 — Step-Level (Privileged) Reward

**Add after Phase 4a is validated.** Terminal-only reward is very sparse for
15-50 step trajectories; models rarely succeed early in training, so gradients
are nearly zero. Step reward dramatically improves signal.

**Approach: `StepRewardEvaluator`**
- Call the webarena-verified HAR oracle after *each* step (not just end of episode)
- Oracle scores partial HAR traces against the task's expected network activity
- Returns a partial-progress scalar at each step → dense reward tensor
- Drop-in replacement in the training loop: same episode structure, richer reward

**Note:** This may also motivate a "browser-use" style agent (with DOM/CSS access)
that can more reliably reach intermediate states, making partial rewards non-trivial.
Defer that agent variant to Phase 2 planning.

---

## Phase 4b — Online RL  (deferred)

Collect and train simultaneously from a live rollout buffer. More sample-efficient
in theory, but adds async worker complexity. Revisit only if offline Phase 4a
plateaus and sample efficiency becomes the bottleneck.

---

## Phase 3 — Multi-Benchmark Coverage  (lowest priority)

- **WorkArena (iframes):** `elementFromPoint` stops at iframe boundaries.
  Need recursive frame traversal — same pattern as BrowserGym's BID assignment
  in `core/observation.py`. See `click_fix.py` docstring.
- **VisualWebArena, MiniWoB++:** No agent code changes needed; just `task_name`.
- **AssistantBench:** May need different action set (more open-ended).

---

## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Coordinate system | 0-999 relative grid | Matches EVOCUA; `window.innerWidth/Height` scaling handles any viewport |
| Click method | `elementFromPoint` (default) | Bypasses BrowserGym's `deviceScaleFactor` division bug; toggle via `--no_efp` |
| Online vs offline | Offline first | Aligns with OSWorld pipeline; easier to debug; GPU is bottleneck not samples |
| Reward granularity | Terminal first, step reward in Ph2 | Proves machinery before adding reward complexity |
| Model in training | Direct `model.generate()` via same messages dict | `_call_llm` seam already supports both vLLM HTTP and direct inference |
