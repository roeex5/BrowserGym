"""Minimal OpenAI-compatible FastAPI server for MolmoWeb-8B using HuggingFace directly.

Bypasses vLLM entirely to avoid the cu130-nightly molmo2 shape mismatch bug.

Usage (inside cu130-nightly Docker container):
    python molmoweb_hf_server.py --model allenai/MolmoWeb-8B --port 8000

Supports: POST /v1/chat/completions  (OpenAI format with image_url content blocks)
"""

import argparse
import base64
import io
import json
import logging
import os
import time
import uuid

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Any
import uvicorn
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()


class _StopOnStrings(StoppingCriteria):
    """Halt generation when any of the given token-ID sequences appears at the end of the buffer."""

    def __init__(self, stop_sequences: list[list[int]]):
        self.stop_sequences = stop_sequences

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for seq in self.stop_sequences:
            n = len(seq)
            if n <= input_ids.shape[-1] and input_ids[0, -n:].tolist() == seq:
                return True
        return False

# Global model/processor (loaded at startup)
_model = None
_processor = None
_model_name = None


def load_model(model_name: str):
    global _model, _processor, _model_name
    logger.info(f"Loading model {model_name}...")
    _processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    _model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    _model.eval()
    _model_name = model_name
    logger.info(f"Model loaded on {next(_model.parameters()).device}")


class ContentBlock(BaseModel):
    type: str
    text: str | None = None
    image_url: dict | None = None


class Message(BaseModel):
    role: str
    content: str | list[ContentBlock]


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    stop: list[str] | None = None


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": _model_name, "object": "model", "created": int(time.time()), "owned_by": "allenai"}]
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Extract images from messages; let apply_chat_template handle text/structure
    images = []
    for msg in req.messages:
        content = msg.content
        if isinstance(content, list):
            for block in content:
                if block.type == "image_url" and block.image_url:
                    url = block.image_url.get("url", "")
                    if url.startswith("data:image/"):
                        header, b64data = url.split(",", 1)
                        img_bytes = base64.b64decode(b64data)
                        images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

    if not images:
        raise HTTPException(status_code=400, detail="No image found in request")

    # Convert OpenAI messages to a format apply_chat_template understands.
    # The Molmo2 chat template places '<|image|>' before the conversation when
    # it finds 'image_url' content blocks — so we pass the raw messages list.
    messages_for_template = [
        {
            "role": msg.role,
            "content": msg.content if isinstance(msg.content, str) else [
                {"type": b.type, **({} if b.type == "text" else {}),
                 **({"text": b.text} if b.type == "text" and b.text else {}),
                 **({"image_url": b.image_url} if b.type == "image_url" and b.image_url else {}),
                }
                for b in msg.content
            ],
        }
        for msg in req.messages
    ]

    prompt_text = _processor.apply_chat_template(
        messages_for_template,
        add_generation_prompt=True,
        tokenize=False,
    )

    # Process with MolmoWeb processor.
    # return_mm_token_type_ids=False is required: Molmo2 uses pure causal attention;
    # enabling mm token_type_ids would apply bidirectional attention to image tokens,
    # which contradicts training and corrupts coordinate predictions.
    inputs = _processor(
        images=images[0] if len(images) == 1 else images,
        text=prompt_text,
        padding=True,
        return_tensors="pt",
        return_mm_token_type_ids=False,
    )
    inputs = {k: v.to(_model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[-1]

    # Build stopping criteria from any requested stop sequences
    stopping_criteria = None
    if req.stop:
        stop_seqs = []
        for s in req.stop:
            ids = _processor.tokenizer.encode(s, add_special_tokens=False)
            if ids:
                stop_seqs.append(ids)
        if stop_seqs:
            stopping_criteria = StoppingCriteriaList([_StopOnStrings(stop_seqs)])

    # Generate
    with torch.inference_mode():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            do_sample=(req.temperature > 0),
            temperature=req.temperature if req.temperature > 0 else None,
            top_p=req.top_p if req.temperature > 0 else None,
            stopping_criteria=stopping_criteria,
        )

    # Decode only the new tokens
    generated_ids = output_ids[0][input_len:]
    response_text = _processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": response_text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": input_len,
            "completion_tokens": len(generated_ids),
            "total_tokens": input_len + len(generated_ids),
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="allenai/MolmoWeb-8B")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    load_model(args.model)
    uvicorn.run(app, host=args.host, port=args.port)
