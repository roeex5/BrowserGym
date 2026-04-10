# Smoke Test — Phase 1 OSWorld-Compat Agent (vLLM / EVOCUA backend)

## Context

This is a self-contained smoke test for the `agents/osworld_compat/` package in
`/home/roee/src/auto/BrowserGym` (branch `gb300`).

The test spins up an EVOCUA vLLM server using the sibling OSWorld repo's
`scripts/benchmark/vllm_manager.py`, then runs the BrowserGym agent for 3 steps
on a trivial openended task and verifies a result file was written.

Working directory for all commands: `/home/roee/src/auto/`

---

## Step 1 — Check GPU availability

```bash
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader
```

Pick a GPU index with enough free memory (≥20 GiB for 8B, ≥40 GiB for 32B).
Use **8B** for the smoke test unless 32B is the only available model.
Set `GPU_ID` to that index (e.g. `GPU_ID=0`).

---

## Step 2 — Start the vLLM server

```bash
cd /home/roee/src/auto/OSWorld
git checkout gb300

python scripts/benchmark/vllm_manager.py start \
    --model meituan/EvoCUA-8B-20260105 \
    --gpus $GPU_ID \
    --tp 1 \
    --port 8000 \
    --timeout 600
```

Exit code 0 means the server is healthy and ready. Exit code 1 means it timed
out or crashed (OOM / config error). Exit code 2 means `--tp` > GPUs.

> **Note:** The script uses Docker image `vllm/vllm-openai:cu130-nightly` and
> requires the model to be cached under `~/.cache/huggingface/`. If the model
> is not cached, set `HF_HUB_OFFLINE=0` inside `vllm_manager.py` before
> running (edit the `"-e", "HF_HUB_OFFLINE=1"` line to `"0"`).

---

## Step 3 — Set environment variables

```bash
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="local-vllm"
```

---

## Step 4 — Activate the BrowserGym venv

```bash
source /home/roee/src/auto/BrowserGym/.venv/bin/activate
```

Verify the agent package is installed:

```bash
python -c "from agent import VLLMOsworldAgent; print('OK')" \
    --directory /home/roee/src/auto/BrowserGym/agents/osworld_compat/
# or simply:
cd /home/roee/src/auto/BrowserGym/agents/osworld_compat
python -c "from agent import VLLMOsworldAgent; print('OK')"
```

If the import fails, reinstall:
```bash
cd /home/roee/src/auto/BrowserGym
uv pip install --python .venv/bin/python -e "browsergym/core[dev]" -e browsergym/experiments -e browsergym/webarena -e browsergym/webarena_verified -e agents/osworld_compat
```

---

## Step 5 — Run the smoke test

```bash
cd /home/roee/src/auto/BrowserGym/agents/osworld_compat

python run.py \
    --backend vllm \
    --model_name "meituan/EvoCUA-8B-20260105" \
    --vllm_base_url "http://localhost:8000/v1" \
    --vllm_api_key "local-vllm" \
    --task_name openended \
    --start_url "https://www.example.com" \
    --max_steps 3 \
    --headless \
    --results_dir ./results
```

> **Why `--model_name meituan/EvoCUA-8B-20260105`?**
> vLLM serves the model under its full HuggingFace ID. The `model` field in the
> OpenAI API call must match exactly, so we pass the full ID here. The shorter
> aliases (`evocua-8b`) are OSWorld-specific shortcuts that don't apply here.

---

## Step 6 — Verify the result

```bash
# Find the most recent result directory
RESULT_DIR=$(ls -td ./results/*/ | head -1)
echo "Result dir: $RESULT_DIR"

# Check the summary
cat "$RESULT_DIR/summary_info.json"
```

Expected fields in `summary_info.json`:
- `"cum_reward"` — cumulative reward (0.0 for openended is fine)
- `"n_steps"` — should be ≤ 3
- `"terminated"` or `"truncated"` — episode end condition

A non-empty JSON file with `n_steps > 0` confirms the agent loop ran end-to-end.

---

## Step 7 — Stop the vLLM server

```bash
cd /home/roee/src/auto/OSWorld
python scripts/benchmark/vllm_manager.py stop --port 8000
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `vllm_manager.py start` exits 1 immediately | Docker not running or image missing | `docker ps` / `docker pull vllm/vllm-openai:cu130-nightly` |
| `vllm_manager.py start` exits 1 after timeout | OOM or model not cached | Check `docker logs vllm_port8000`; verify HF cache |
| `openai.AuthenticationError` | Wrong API key | Ensure `OPENAI_API_KEY=local-vllm` (not `none`) |
| `openai.NotFoundError: model not found` | Model name mismatch | Pass `--model_name meituan/EvoCUA-8B-20260105` |
| `ImportError: openai` | openai not in venv | `uv pip install --python .venv/bin/python "openai>=1.0.0"` |
| `playwright._impl._errors.Error` | Chromium missing/display | `playwright install chromium`; confirm `--headless` flag |
| `libasound2` error | Missing system lib | `sudo apt-get install -y libasound2t64` |

---

## Alternative: Claude backend (no GPU needed)

If the GPU is occupied or vLLM setup is inconvenient, test the Claude backend instead:

```bash
export ANTHROPIC_API_KEY="<your-key>"

cd /home/roee/src/auto/BrowserGym/agents/osworld_compat
python run.py \
    --backend claude \
    --model_name "claude-haiku-4-5-20251001" \
    --task_name openended \
    --start_url "https://www.example.com" \
    --max_steps 3 \
    --headless \
    --results_dir ./results
```

Use `claude-haiku-4-5-20251001` (cheapest/fastest) for smoke testing.
