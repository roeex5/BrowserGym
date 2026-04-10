# RL Training Roadmap — BrowserGym / OSWorld-Compat Agent

## Goal

Train an OSWorld-compatible web agent via RL on WebArena-Verified tasks, using
the same model weights and coordinate-action interface as OSWorld so trajectories
transfer bidirectionally.

---

## Completed

### Phase 1 — Agent infrastructure

- `OsworldCompatAgent` base class (screenshot + AXTree + 0-999 coordinate actions)
- `ClaudeOsworldAgent` (Anthropic API backend)
- `VLLMOsworldAgent` (OpenAI-compatible backend — vLLM, TRL, direct model.generate)
- `click_fix.py`: 0-999 → viewport pixel translation + optional elementFromPoint fix
  - `mouse_click`: uses `document.elementFromPoint(px, py).click()` via CDP — bypasses BrowserGym's `deviceScaleFactor` division bug
  - `mouse_click_direct`: uses `page.mouse.click(px, py)` — direct Playwright path for comparison/debugging
  - Both translate EVOCUA-style 0-999 model coordinates to actual viewport pixels at click-time via `window.innerWidth/innerHeight`
- `prompts.py`: system prompt documents the 0-999 coordinate space; `build_user_message_openai()` for vLLM/OpenAI format with Qwen3-VL `smart_resize`
- `_parse_action`: handles three formats — native `` ```action `` block, EVOCUA `` ```json `` block (`{action, action_args}`), RETRIEVE completion JSON
- `EVOCUAOsworldAgent` (commit `5c92cd6`): native S2 prompt (`<tool_call>` XML), screenshot-only (no AXTree), MUTATE JSON termination format
  - `--backend evocua` in CLI runner
  - `terminate(success)` → `send_msg_to_user('{"task_type": "mutate", "status": "SUCCESS", ...}')` for AgentResponseEvaluator compatibility
- CLI runner (`run.py`) with `--backend {claude,vllm,evocua}` and `--no_efp` flag
- Full test suite: 46 tests, all passing
- **End-to-end validated with EvoCUA-32B on GPU:**
  - Task: `webarena_verified.196.516.2` ("Add product to wishlist")
  - Agent clicks "Add to Wish List" at (628, 922) — correct element, one step
  - AgentResponseEvaluator: PASS | NetworkEventEvaluator: PASS
  - **cum_reward: 1.0** — Phase 1 complete ✓
- Discovered + fixed bug in `webarena_verified` package: `parse_har_content` ignored `params`
  format in Playwright traces (used when POST data submitted via JavaScript `element.click()`)
- Storage symlinks:
  - `benchmark_results/` → `/mnt/data/roee/benchmark_results/browsergym`
  - `train_runs/` → `/mnt/data/roee/train_runs/browsergym`

---

## Phase 4a — Minimal Offline RL Loop  ✓ COMPLETE

All components implemented and end-to-end validated on GB300 server (2026-04-10).

**Serving strategy:** Collection uses vLLM HTTP endpoint (`logprobs=True` → captures `action_logprob` at rollout time).
Training uses HuggingFace model + LoRA (vLLM stopped to free GPU VRAM). After training, vLLM restarted with updated LoRA weights.
Restart cost (~5 min for EvoCUA-32B) amortized over N episodes per round.

**End-to-end smoke test results (GB300, 2026-04-10):**
- Task `webarena_verified.196.516.2` × 2 rollouts: both reward=1.0, `action_logprob` values -21.3/-19.7 (real vLLM token logprobs)
- GRPO correctly identifies zero-variance group (both succeed — need mixed-outcome tasks for real gradient signal)
- Trajectory JSON: messages + action_logprob + response all serialised correctly
- 4 new files: `tasks.py`, `trajectory.py`, `collect.py`, `config.py`, `grpo.py`, `policy.py`, `train.py`, `eval.py`
- 63 unit tests, all passing

**Why offline first**

### Why offline first

- Aligns with the existing OSWorld offline training pipeline (same pattern)
- Decouple trajectory collection from training — easier to debug each independently
- Browser steps are slow (~1-3s each); GPU is the bottleneck, not sample collection
- Can replay / inspect trajectories without re-running the environment

### Components

#### 1. Trajectory Collector (`collect.py`)

Run N episodes of the BrowserGym agent, serialize each step's full context to disk.

**What to serialize per episode:**
```python
{
  "task_name": "webarena_verified.0.108.0",
  "task_seed": 42,
  "steps": [
    {
      "messages": [...],          # full messages list sent to LLM (system + history + user)
      "response": "...",          # raw LLM response text
      "action": "mouse_click(...)",
      "action_error": "",         # BrowserGym action execution error if any
    },
    ...
  ],
  "cum_reward": 0.0,              # terminal binary reward from summary_info.json
  "n_steps": 15,
  "truncated": true,
}
```

**Storage format:** One JSON file per episode, written to `train_runs/trajectories/<run_id>/`.

**Implementation seam:** `VLLMOsworldAgent._call_llm()` already receives the full
`messages` list and returns the raw response string. The collector wraps this by
subclassing or monkey-patching `_call_llm` to intercept and record before returning.

**Parallelism:** Run multiple BrowserGym episodes in parallel using Python
`multiprocessing` or `concurrent.futures`. Each worker gets its own browser
instance. Episode-level parallelism, not step-level (steps within an episode are
sequential).

**Task sampling:** Sample from a fixed train split of webarena_verified tasks.
Hold out a fixed eval split (e.g., 20%) from the start — never used for collection.

#### 2. Reward Signal

Terminal binary reward is already written by BrowserGym's experiment loop to
`summary_info.json` → `cum_reward` (0.0 or 1.0). Read this directly from the
experiment directory at the end of each episode.

No additional reward engineering for Phase 4a. The signal is very sparse
(models rarely succeed early), but that's expected and fine — Phase 4a is about
validating gradient flow, not about high sample efficiency.

#### 3. Training Loop (`train.py`)

Offline RL on collected trajectories. **Algorithm: GRPO** (Group Relative Policy
Optimization — same as OSWorld's training pipeline).

**Why GRPO over PPO:**
- No separate critic/value network — saves GPU memory
- Works directly on grouped completions (multiple rollouts per prompt)
- TRL has native GRPO support (`trl.GRPOTrainer`)

**Training loop per round:**
```
collect N episodes (vLLM inference on GPU)
    ↓
compute per-episode reward (cum_reward from summary_info.json)
    ↓
run GRPO update on collected (messages, response, reward) triples
    ↓
save checkpoint to train_runs/checkpoints/<run_id>/step_N/
    ↓
redeploy checkpoint to vLLM (restart server with new weights)
    ↓
repeat
```

**Grouping for GRPO:** GRPO needs multiple completions per prompt to compute
relative rewards. Two options:
- **Option A:** Run the same task N times with temperature > 0 — natural diversity from stochasticity
- **Option B:** Group by prompt hash — collect all episodes sharing a prefix, compute group reward

Option A is simpler for offline RL; start with this.

**TRL integration:**
```python
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(
    model=model,                        # Qwen3-VL or EvoCUA
    reward_funcs=[episode_reward_fn],   # returns cum_reward per completion
    args=GRPOConfig(
        output_dir="train_runs/checkpoints/...",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=1e-6,
        bf16=True,
        ...
    ),
    train_dataset=trajectory_dataset,
)
trainer.train()
```

The `trajectory_dataset` is a HuggingFace `Dataset` constructed from the
serialized JSON trajectories.

#### 4. Evaluation Harness (`eval.py`)

After each training round, run the updated model on a fixed held-out eval set.
Track `cum_reward` (success rate) over training rounds.

```
eval set: fixed 20% split of webarena_verified tasks (same tasks every round)
metric: success_rate = mean(cum_reward) over eval episodes
output: eval_results/<run_id>/round_N.json with per-task and aggregate stats
```

Eval uses the same `run.py` machinery, just pointed at the new checkpoint.

### File plan

| File | Responsibility |
|------|---------------|
| `agents/osworld_compat/collect.py` | Trajectory collector — runs N episodes, serializes to disk |
| `agents/osworld_compat/train.py` | GRPO training loop — loads trajectories, runs TRL, saves checkpoint |
| `agents/osworld_compat/eval.py` | Evaluation harness — fixed eval set, tracks success rate over rounds |
| `agents/osworld_compat/dataset.py` | HuggingFace Dataset builder from serialized trajectories |
| `train_runs/` symlink | Points to `/mnt/data/roee/train_runs/browsergym` for checkpoint/trajectory storage |

### GPU and resource requirements

#### Inference (trajectory collection)

| Model | GPUs needed | Memory | Notes |
|-------|------------|--------|-------|
| EvoCUA-8B | 1× A100/H100 | ~20 GB | tp=1, bf16 |
| EvoCUA-32B | 2× A100 80GB or 4× A100 40GB | ~70 GB | tp=2 or tp=4, bf16 |

Collection is CPU-bound on browser steps (~1-3s per step). The GPU is lightly
loaded during collection — model generates one response per step, then waits for
the browser. **A GPU shared with another workload at low utilization is fine for collection.**

#### Training (GRPO)

| Model | GPUs needed | Memory | Notes |
|-------|------------|--------|-------|
| EvoCUA-8B | 1-2× A100/H100 80GB | ~60 GB peak | FSDP or DeepSpeed ZeRO-2 |
| EvoCUA-32B | 4× A100/H100 80GB | ~250 GB peak | FSDP ZeRO-3 or 4× H100 |

Training needs **dedicated GPUs** — it's compute-intensive and cannot share.
Collection and training run sequentially (not simultaneously), so they can use
the same GPUs in alternating phases.

#### Browser infrastructure

- Chromium: 1 instance per parallel collection worker. Each uses ~300-500 MB RAM.
- Recommend: 4-8 parallel workers → ~2-4 GB RAM for browsers
- Webarena-verified Docker containers: 6 services (~4 GB RAM total, minimal CPU)

#### Disk

| Data | Estimate |
|------|---------|
| One trajectory (15 steps × ~500 KB screenshot) | ~7-10 MB |
| 1,000 episodes | ~7-10 GB |
| 8B model checkpoint | ~16 GB |
| 32B model checkpoint | ~64 GB |
| 5 checkpoints + 1,000 episodes | ~100-150 GB |

All written to `/mnt/data/roee/train_runs/browsergym` via the `train_runs/` symlink.

#### Summary — minimal viable Phase 4a setup

- **1 GPU for collection** (shared is fine — light utilization)
- **2 GPUs dedicated for training** (8B model; need to be idle during training runs)
- **500 GB free disk** on `/mnt/data/roee` (comfortable headroom for multiple rounds)
- **Webarena-verified Docker stack** running (6 containers, already set up)
- **Python deps**: `trl>=0.12`, `transformers>=4.50`, `peft`, `accelerate`, `torch`, `vllm`

---

## Phase 2 — Step-Level (Privileged) Reward

**Add after Phase 4a is validated.** Terminal-only reward is very sparse for
15-50 step trajectories; models rarely succeed early in training, so gradients
are nearly zero. Step reward dramatically improves signal.

### Approach: `StepRewardEvaluator`

- Call the webarena-verified HAR oracle after *each* step (not just end of episode)
- Oracle scores partial HAR traces against the task's expected network activity
- Returns a partial-progress scalar at each step → dense reward tensor
- Drop-in replacement in the training loop: same episode structure, richer reward

**Implementation:** BrowserGym's `BrowserEnv` already captures the HAR incrementally.
The evaluator (`browsergym.webarena_verified.evaluators`) can be called mid-episode
with the partial HAR. Need to verify the evaluator is idempotent and fast enough
to call at every step (~50-100ms budget per step to avoid dominating episode time).

**Note:** This may also motivate a "browser-use" style agent (with DOM/CSS access)
that can more reliably reach intermediate states, making partial rewards non-trivial.
Defer that agent variant to Phase 2 planning.

---

## Phase 4b — Online RL  (deferred)

Collect and train simultaneously from a live rollout buffer. More sample-efficient
in theory, but adds async worker complexity. Revisit only if offline Phase 4a
plateaus and sample efficiency becomes the bottleneck.

**Why deferred:** In the offline setting the GPU is idle during collection and idle
during inference. Online RL requires the model to be loaded simultaneously for both
rollout generation and gradient updates — memory-wise this means either a smaller
model or more GPUs, and the async coordination is tricky to get right.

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
| RL algorithm | GRPO (TRL) | No critic network (saves GPU), native TRL support, same as OSWorld pipeline |
| Model in training | Direct `model.generate()` via same messages dict | `_call_llm` seam already supports both vLLM HTTP and direct inference |
| Trajectory storage | JSON per episode on `/mnt/data/roee` | Simple to inspect, replay without re-running env, aligns with OSWorld pattern |
