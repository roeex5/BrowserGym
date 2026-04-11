"""CLI runner for the OSWorld-compatible agent on BrowserGym tasks."""

import argparse
import dataclasses

from browsergym.experiments import AbstractAgentArgs, EnvArgs, ExpArgs, get_exp_result

from agent import ClaudeOsworldAgent, VLLMOsworldAgent, EVOCUAOsworldAgent
from molmoweb_agent import MolmoWebAgentArgs


@dataclasses.dataclass
class ClaudeAgentArgs(AbstractAgentArgs):
    model_name: str = "claude-sonnet-4-6"
    use_element_from_point: bool = True

    def make_agent(self):
        return ClaudeOsworldAgent(
            model_name=self.model_name,
            use_element_from_point=self.use_element_from_point,
        )


@dataclasses.dataclass
class EVOCUAAgentArgs(AbstractAgentArgs):
    """Agent args for EVOCUAOsworldAgent — native S2 prompt, no AXTree, <tool_call> parser."""
    model_name: str = "meituan/EvoCUA-32B-20260105"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "none"
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 0.9
    use_element_from_point: bool = True

    def make_agent(self):
        return EVOCUAOsworldAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            use_element_from_point=self.use_element_from_point,
        )


@dataclasses.dataclass
class VLLMAgentArgs(AbstractAgentArgs):
    model_name: str = "evocua-32b"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "none"
    resize_for_qwen: bool = True
    max_tokens: int = 32768
    temperature: float = 0.0
    top_p: float = 0.9
    use_element_from_point: bool = True

    def make_agent(self):
        return VLLMOsworldAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            resize_for_qwen=self.resize_for_qwen,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            use_element_from_point=self.use_element_from_point,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Run OSWorld-compatible agent on a BrowserGym task")
    parser.add_argument(
        "--task_name",
        type=str,
        default="openended",
        help="BrowserGym task ID, e.g. 'webarena_verified.0.108.0'",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["claude", "vllm", "evocua", "molmoweb"],
        default="claude",
        help="Inference backend: 'claude' (Anthropic API), 'vllm' (OpenAI-compat), or 'evocua' (EVOCUA S2 native prompt)",
    )
    parser.add_argument("--model_name", type=str, default=None,
                        help="Model name (default: claude-sonnet-4-6 for claude, evocua-32b for vllm)")
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--start_url", type=str, default="https://www.example.com",
                        help="Start URL for openended task only")
    # vLLM-specific args
    parser.add_argument("--vllm_base_url", type=str, default="http://localhost:8000/v1",
                        help="vLLM server base URL (backend=vllm only)")
    parser.add_argument("--vllm_api_key", type=str, default="none",
                        help="vLLM API key (backend=vllm only)")
    parser.add_argument("--vllm_temperature", type=float, default=0.0)
    parser.add_argument("--vllm_max_tokens", type=int, default=32768)
    parser.add_argument("--no_efp", action="store_true", default=False,
                        help="Disable elementFromPoint; use page.mouse.click directly (for debugging)")
    return parser.parse_args()


def main():
    args = parse_args()

    env_args = EnvArgs(
        task_name=args.task_name,
        task_seed=42,
        max_steps=args.max_steps,
        headless=args.headless,
        task_kwargs={"start_url": args.start_url} if args.task_name == "openended" else {},
    )

    use_efp = not args.no_efp
    if args.backend == "claude":
        model_name = args.model_name or "claude-sonnet-4-6"
        agent_args = ClaudeAgentArgs(model_name=model_name, use_element_from_point=use_efp)
    elif args.backend == "evocua":
        model_name = args.model_name or "meituan/EvoCUA-32B-20260105"
        agent_args = EVOCUAAgentArgs(
            model_name=model_name,
            base_url=args.vllm_base_url,
            api_key=args.vllm_api_key,
            temperature=args.vllm_temperature,
            max_tokens=args.vllm_max_tokens,
            use_element_from_point=use_efp,
        )
    elif args.backend == "molmoweb":
        model_name = args.model_name or "allenai/MolmoWeb-8B"
        agent_args = MolmoWebAgentArgs(
            model_name=model_name,
            base_url=args.vllm_base_url,
            api_key=args.vllm_api_key,
            temperature=0.7,
            top_p=0.8,
            max_tokens=1024,
        )
    else:  # vllm
        model_name = args.model_name or "evocua-32b"
        agent_args = VLLMAgentArgs(
            model_name=model_name,
            base_url=args.vllm_base_url,
            api_key=args.vllm_api_key,
            temperature=args.vllm_temperature,
            max_tokens=args.vllm_max_tokens,
            use_element_from_point=use_efp,
        )

    exp_args = ExpArgs(
        env_args=env_args,
        agent_args=agent_args,
    )

    exp_args.prepare(args.results_dir)
    exp_args.run()

    result = get_exp_result(exp_args.exp_dir)
    record = result.get_exp_record()
    for key, val in record.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()
