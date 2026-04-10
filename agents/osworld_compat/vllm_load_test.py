#!/usr/bin/env python3
"""
vllm_load_test.py — Concurrent multimodal load test for vLLM.

Fires N simultaneous chat/completions requests with a real screenshot payload,
reports per-request latency, GPU utilization (GPUs 4+5), and whether vLLM survived.

Usage:
    python vllm_load_test.py --concurrency 1
    python vllm_load_test.py --concurrency 2
    ...
"""
import argparse
import base64
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from openai import OpenAI

# Fake 1280x720 screenshot as base64 JPEG (realistic size)
def _make_screenshot_b64() -> str:
    img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

SCREENSHOT_B64 = _make_screenshot_b64()

SYSTEM_PROMPT = (
    "You are a GUI agent. You will be given a screenshot and a task. "
    "Respond with a single action in <tool_call> format."
)

USER_MESSAGE = [
    {"type": "text", "text": "Task: Find the search bar and type 'laptop'. What action do you take?"},
    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{SCREENSHOT_B64}"}},
]


def _query_gpu_util():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
             "--format=csv,noheader", "--id=4,5"],
            text=True,
        )
        return out.strip()
    except Exception:
        return "nvidia-smi unavailable"


def _one_request(client: OpenAI, model_name: str, idx: int) -> dict:
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_MESSAGE},
            ],
            max_tokens=256,
            temperature=0.1,
        )
        latency = time.time() - t0
        return {"idx": idx, "ok": True, "latency": latency,
                "tokens": resp.usage.completion_tokens if resp.usage else 0}
    except Exception as exc:
        return {"idx": idx, "ok": False, "latency": time.time() - t0, "error": str(exc)[:120]}


def run_test(concurrency: int, base_url: str, model_name: str):
    client = OpenAI(base_url=base_url, api_key="none")

    print(f"\n{'='*60}")
    print(f"Concurrency={concurrency} | GPU util before:")
    print(_query_gpu_util())
    print(f"{'='*60}")

    # Poll GPU util during the test
    gpu_samples = []
    stop_poll = threading.Event()
    def _poll():
        while not stop_poll.is_set():
            gpu_samples.append(_query_gpu_util())
            time.sleep(1)
    poll_thread = threading.Thread(target=_poll, daemon=True)
    poll_thread.start()

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one_request, client, model_name, i) for i in range(concurrency)]
        for f in as_completed(futs):
            results.append(f.result())
    elapsed = time.time() - t0

    stop_poll.set()
    poll_thread.join(timeout=2)

    ok = [r for r in results if r["ok"]]
    fail = [r for r in results if not r["ok"]]
    avg_lat = sum(r["latency"] for r in ok) / max(len(ok), 1)

    print(f"\nResults: {len(ok)}/{concurrency} succeeded in {elapsed:.1f}s | avg latency {avg_lat:.1f}s")
    for r in results:
        status = f"OK {r['latency']:.1f}s ({r.get('tokens',0)} tok)" if r["ok"] else f"FAIL {r.get('error','')}"
        print(f"  [{r['idx']}] {status}")
    if fail:
        print(f"\n⚠ {len(fail)} FAILURES — vLLM may have crashed")

    # Show peak GPU util
    if gpu_samples:
        print(f"\nGPU samples during test ({len(gpu_samples)} readings):")
        print(f"  First: {gpu_samples[0]}")
        print(f"  Last:  {gpu_samples[-1]}")

    # Verify vLLM still alive
    try:
        client.models.list()
        print("\n✓ vLLM still responding after test")
        alive = True
    except Exception as e:
        print(f"\n✗ vLLM DOWN after test: {e}")
        alive = False

    return alive


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--base_url", default="http://localhost:8100/v1")
    p.add_argument("--model_name", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--staircase", action="store_true",
                   help="Run 1→2→4→6→8 automatically, stopping on first crash")
    args = p.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="none")

    if args.staircase:
        for n in [1, 2, 4, 6, 8]:
            print(f"\n>>> Testing concurrency={n}")
            alive = run_test(n, args.base_url, args.model_name)
            if not alive:
                print(f"\n✗ vLLM crashed at concurrency={n}. Stopping staircase.")
                break
            print(f">>> concurrency={n} passed. Waiting 5s before next tier...")
            time.sleep(5)
    else:
        run_test(args.concurrency, args.base_url, args.model_name)


if __name__ == "__main__":
    main()
