"""CLI runner for the OSWorld-compatible agent on BrowserGym tasks."""

import argparse
import dataclasses

from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result
from browsergym.experiments.agent import AbstractAgentArgs

from agent import ClaudeOsworldAgent


@dataclasses.dataclass
class ClaudeAgentArgs(AbstractAgentArgs):
    model_name: str = "claude-sonnet-4-6"

    def make_agent(self):
        return ClaudeOsworldAgent(model_name=self.model_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Run OSWorld-compatible agent on a BrowserGym task")
    parser.add_argument(
        "--task_name",
        type=str,
        default="openended",
        help="BrowserGym task ID, e.g. 'webarena_verified.0.108.0'",
    )
    parser.add_argument("--model_name", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument(
        "--start_url",
        type=str,
        default="https://www.example.com",
        help="Start URL for openended task only",
    )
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

    exp_args = ExpArgs(
        env_args=env_args,
        agent_args=ClaudeAgentArgs(model_name=args.model_name),
    )

    exp_args.prepare(args.results_dir)
    exp_args.run()

    result = get_exp_result(exp_args.exp_dir)
    record = result.get_exp_record()
    for key, val in record.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()
