# agents/osworld_compat/policy.py
"""
BrowserGym LoRA policy for GRPO training.

Simplified from OSWorld's HFPolicy (rl_training/policy.py):
- No generate() — collection uses vLLM HTTP
- No _build_messages() — messages stored in BrowserGymStep.messages at collection
- _logprobs_forward() reads step.messages directly
- LoRA wrapping, compute_logprobs_current/ref, save_lora/load_lora are identical
"""
from __future__ import annotations

import logging
from typing import List

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import get_peft_model, LoraConfig, TaskType

from config import RLConfig
from trajectory import BrowserGymTrajectory

logger = logging.getLogger("policy")


class BrowserGymPolicy:
    """
    Wraps Qwen3-VL (EvoCUA-32B) with LoRA for GRPO training.

    GPU requirement: EvoCUA-32B needs ~70 GB VRAM in bf16. Use tensor_parallel
    or device_map="auto" across 2+ GPUs.

    Args:
        config:       RLConfig with model_name_or_path, LoRA hyperparameters
    """

    def __init__(self, config: RLConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading processor from {config.model_name_or_path}")
        self.processor = AutoProcessor.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=True,
        )

        logger.info(f"Loading model from {config.model_name_or_path}")
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        base_model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.model.print_trainable_parameters()

    def lora_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def _process_inputs(self, messages: list[dict]) -> dict[str, torch.Tensor]:
        """
        Tokenise an OpenAI-format messages list into model inputs.

        Uses Qwen3-VL's process_vision_info to extract image tensors from
        base64-encoded image_url content blocks stored in step.messages.
        """
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError:
            try:
                from mm_agents.utils.qwen_vl_utils import process_vision_info  # type: ignore
            except ImportError:
                process_vision_info = None  # type: ignore

        if process_vision_info is not None:
            image_inputs, _ = process_vision_info(messages)
        else:
            image_inputs = None

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in inputs.items()}

    def _logprobs_forward(
        self,
        trajectories: List[BrowserGymTrajectory],
        requires_grad: bool,
    ) -> list[list]:
        """
        Compute action log-probs by running a forward pass over stored messages.

        For each (trajectory, step), the prompt is step.messages and the
        completion is step.response (raw LLM output text before action parsing).

        Returns list[list[Tensor]] if requires_grad, list[list[float]] otherwise.
        """
        results = []
        grad_ctx = torch.enable_grad if requires_grad else torch.no_grad

        with grad_ctx():
            for traj in trajectories:
                step_logprobs = []
                for step in traj.steps:
                    # Tokenise prompt from stored messages
                    prompt_inputs = self._process_inputs(step.messages)
                    prompt_len = prompt_inputs["input_ids"].shape[1]

                    # Tokenise action text (the raw response, not the parsed action)
                    action_enc = self.processor.tokenizer(
                        step.response,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    action_ids = action_enc.input_ids.to(self.device)
                    action_len = action_ids.shape[1]

                    if action_len == 0:
                        lp = torch.tensor(0.0) if requires_grad else 0.0
                        step_logprobs.append(lp)
                        continue

                    full_ids = torch.cat(
                        [prompt_inputs["input_ids"], action_ids], dim=-1
                    )
                    prompt_mask = prompt_inputs.get(
                        "attention_mask",
                        torch.ones_like(prompt_inputs["input_ids"]),
                    )
                    full_mask = torch.cat(
                        [prompt_mask, torch.ones_like(action_ids)], dim=-1
                    )

                    extra = {
                        k: v for k, v in prompt_inputs.items()
                        if k not in ("input_ids", "attention_mask")
                    }
                    out = self.model(
                        input_ids=full_ids,
                        attention_mask=full_mask,
                        **extra,
                    )

                    # Logits at positions [prompt_len-1 .. prompt_len+action_len-2]
                    # predict tokens at [prompt_len .. prompt_len+action_len-1]
                    action_logits = out.logits[
                        0, prompt_len - 1 : prompt_len - 1 + action_len, :
                    ]
                    log_probs = torch.log_softmax(action_logits, dim=-1)
                    action_logprob = log_probs[range(action_len), action_ids[0]].sum()

                    if requires_grad:
                        step_logprobs.append(action_logprob)
                    else:
                        step_logprobs.append(action_logprob.item())

                results.append(step_logprobs)
        return results

    def compute_logprobs_current(
        self, trajectories: List[BrowserGymTrajectory]
    ) -> list[list[torch.Tensor]]:
        """Recompute log-probs under current (LoRA) weights WITH gradients."""
        return self._logprobs_forward(trajectories, requires_grad=True)

    def compute_logprobs_ref(
        self, trajectories: List[BrowserGymTrajectory]
    ) -> list[list[float]]:
        """Log-probs under reference (base, no-LoRA) weights WITHOUT gradients."""
        with self.model.disable_adapter():
            return self._logprobs_forward(trajectories, requires_grad=False)

    def save_lora(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        logger.info(f"LoRA checkpoint saved → {path}")

    def load_lora(self, path: str) -> None:
        from peft import PeftModel
        if hasattr(self.model, "base_model"):
            raw_base = self.model.base_model.model
        else:
            raw_base = self.model
        self.model = PeftModel.from_pretrained(raw_base, path)
        self.model.enable_input_require_grads()
        logger.info(f"LoRA checkpoint loaded ← {path}")
