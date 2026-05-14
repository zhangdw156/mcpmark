#!/usr/bin/env python3
"""
Dedicated CLI for concurrent MCPMark filesystem evaluation.

Usage:
    python run_filesystem.py \
        --model-name astra-sp-noprefix \
        --base-url http://localhost:8000/v1 \
        --max-concurrency 4 \
        --task-suite standard \
        --tasks all \
        --k 1 \
        --timeout 3600 \
        --output-dir ./results \
        --exp-name my_exp
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser(
        description="MCPMark Filesystem Evaluation (concurrent)"
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Model name for LiteLLM (e.g. 'gpt-4o' or custom vLLM model name)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="LLM API base URL (e.g. http://localhost:8000/v1 for vLLM)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (default: from OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=4,
        help="Max parallel tasks (default: 4)",
    )
    parser.add_argument(
        "--task-suite",
        default="standard",
        choices=["standard", "easy"],
        help="Task suite: standard (30 tasks) or easy (10 tasks)",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help='Task filter: "all", "category_id", or "category_id/task_id"',
    )
    parser.add_argument(
        "--k",
        type=int,
        default=1,
        help="Number of evaluation runs for pass@k (default: 1)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-task timeout in seconds (default: 3600)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results"),
        help="Output directory (default: ./results)",
    )
    parser.add_argument(
        "--exp-name",
        default=None,
        help="Experiment name (default: timestamp). Required when k > 1.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="default",
        choices=["default", "minimal", "low", "medium", "high"],
    )
    parser.add_argument(
        "--agent",
        default="mcpmark",
        help="Agent implementation (default: mcpmark)",
    )
    parser.add_argument(
        "--compaction-token",
        type=int,
        default=999_999_999,
        help="Auto-compact conversation at this token threshold",
    )

    args = parser.parse_args()

    load_dotenv(dotenv_path=".mcp_env", override=False)

    if args.base_url:
        os.environ["OPENAI_BASE_URL"] = args.base_url

    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key

    if args.k > 1 and args.exp_name is None:
        parser.error("--exp-name is required when --k > 1")

    if args.exp_name is None:
        args.exp_name = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

    from src.concurrent_evaluator import ConcurrentFilesystemEvaluator
    from src.logger import get_logger

    logger = get_logger(__name__)

    for run_idx in range(1, args.k + 1):
        run_exp_name = f"run-{run_idx}"
        run_output_dir = args.output_dir / args.exp_name

        logger.info(
            f"\n{'='*60}\n"
            f"Run {run_idx}/{args.k} | model={args.model_name} | "
            f"concurrency={args.max_concurrency} | suite={args.task_suite}\n"
            f"{'='*60}"
        )

        evaluator = ConcurrentFilesystemEvaluator(
            model=args.model_name,
            max_concurrency=args.max_concurrency,
            timeout=args.timeout,
            exp_name=run_exp_name,
            output_dir=run_output_dir,
            task_suite=args.task_suite,
            reasoning_effort=args.reasoning_effort,
            agent_name=args.agent,
            compaction_token=args.compaction_token,
            base_url_override=args.base_url,
        )

        report = evaluator.run(args.tasks)
        print(
            f"Run {run_idx}/{args.k}: "
            f"{report.successful_tasks}/{report.total_tasks} passed "
            f"({report.success_rate:.1f}%)"
        )

    if args.k > 1:
        print(
            f"\nAll {args.k} runs complete. "
            f"Aggregate with: python -m src.aggregators.aggregate_results "
            f"--exp-name {args.exp_name}"
        )


if __name__ == "__main__":
    main()
