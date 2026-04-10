# agents/osworld_compat/config.py
"""
Hyperparameter configuration for BrowserGym offline RL (Phase 4a).

Mirrors OSWorld's rl_training/config.py but replaces OSWorld-specific
fields (path_to_vm, provider_name) with BrowserGym equivalents.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RLConfig:
    # --- Model ---
    model_name_or_path: str = "meituan/EvoCUA-32B-20260105"
    max_tokens: int = 4096

    # --- LoRA (same values as OSWorld; verify layer names match Qwen3-VL before first run) ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # --- GRPO ---
    # G=4 means 4 rollouts per task per iteration. std(R)=0 groups are skipped.
    grpo_group_size: int = 4
    grpo_kl_coeff: float = 0.01    # KL penalty; prevents catastrophic forgetting
    grpo_eps: float = 1e-8          # advantage normalisation epsilon

    # --- Optimiser ---
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0

    # --- Collection ---
    # temperature MUST be > 0 for GRPO to have group variance (std(R) != 0)
    temperature: float = 0.5
    max_steps: int = 15             # BrowserGym episode step limit
    n_iterations: int = 20          # collection → training rounds
    tasks_per_iteration: int = 8    # distinct tasks per round
    headless: bool = True

    # --- Paths ---
    # train_runs/ symlink points to /mnt/data/roee/train_runs/browsergym
    trajectories_dir: str = "./train_runs/trajectories"
    checkpoint_dir: str = "./train_runs/checkpoints"
    results_dir: str = "./results"
    task_split_path: str = "./train_runs/task_split.json"

    # --- vLLM (collection) ---
    vllm_base_url: str = "http://localhost:8100/v1"
    vllm_api_key: str = "none"

    # --- WebArena env vars ---
    wa_shopping: str = "http://localhost:7770"
    wa_shopping_admin: str = "http://localhost:7771"
    wa_reddit: str = "http://localhost:9999"
    wa_gitlab: str = "http://localhost:9999"
    wa_wikipedia: str = "http://localhost:9999"
    wa_map: str = "http://localhost:9999"
    wa_homepage: str = "http://localhost:9999"

    def wa_env(self) -> dict[str, str]:
        """Return WebArena environment variable dict for os.environ injection."""
        return {
            "WA_SHOPPING": self.wa_shopping,
            "WA_SHOPPING_ADMIN": self.wa_shopping_admin,
            "WA_REDDIT": self.wa_reddit,
            "WA_GITLAB": self.wa_gitlab,
            "WA_WIKIPEDIA": self.wa_wikipedia,
            "WA_MAP": self.wa_map,
            "WA_HOMEPAGE": self.wa_homepage,
        }
