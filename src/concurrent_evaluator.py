"""
Concurrent Filesystem Evaluator for MCPMark.

Runs filesystem tasks concurrently using asyncio.Semaphore for parallelism.
Each task gets its own StateManager and Agent instance for full isolation.
"""

import asyncio
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from src.agents import AGENT_REGISTRY
from src.concurrent_state_manager import ConcurrentFilesystemStateManager
from src.errors import is_retryable_error
from src.logger import get_logger
from src.mcp_services.filesystem.filesystem_task_manager import FilesystemTaskManager
from src.model_config import ModelConfig
from src.results_reporter import EvaluationReport, ResultsReporter, TaskResult

logger = get_logger(__name__)


class ConcurrentFilesystemEvaluator:
    def __init__(
        self,
        model: str,
        max_concurrency: int = 4,
        timeout: int = 3600,
        exp_name: str = "run-1",
        output_dir: Path = Path("./results"),
        task_suite: str = "standard",
        reasoning_effort: str = "default",
        agent_name: str = "mcpmark",
        compaction_token: int = 999_999_999,
        base_url_override: Optional[str] = None,
    ):
        self.max_concurrency = max_concurrency
        self.timeout = timeout
        self.agent_name = (agent_name or "mcpmark").lower()
        self.task_suite = (task_suite or "standard").lower()
        self.reasoning_effort = reasoning_effort
        self.compaction_token = compaction_token
        self.model_name = model

        if self.agent_name not in AGENT_REGISTRY:
            raise ValueError(
                f"Unsupported agent '{agent_name}'. Available: {sorted(AGENT_REGISTRY)}"
            )

        model_config = ModelConfig(self.model_name)
        self.api_key = model_config.api_key
        self.base_url = base_url_override or model_config.base_url
        self.litellm_input_model_name = model_config.litellm_input_model_name

        self.litellm_run_model_name = None

        self.task_manager = FilesystemTaskManager(task_suite=self.task_suite)
        self.results_reporter = ResultsReporter()

        if self.reasoning_effort != "default":
            model_slug = self.model_name.replace(".", "-") + "-" + self.reasoning_effort
        else:
            model_slug = self.model_name.replace(".", "-")

        suite_suffix = (
            "" if self.task_suite in ("standard", "", None) else f"-{self.task_suite}"
        )
        service_dir_name = f"filesystem{suite_suffix}"
        self.base_experiment_dir = output_dir / f"{model_slug}__{service_dir_name}" / exp_name
        self.base_experiment_dir.mkdir(parents=True, exist_ok=True)

    def _get_model_config_dict(self) -> Dict[str, Any]:
        return {
            "mcp_service": "filesystem",
            "model_name": self.model_name,
            "litellm_run_model_name": self.litellm_run_model_name,
            "reasoning_effort": self.reasoning_effort,
            "timeout": self.timeout,
            "agent_name": self.agent_name,
        }

    def _get_task_output_dir(self, task) -> Path:
        category_id = task.category_id if task.category_id else "uncategorized"
        return self.base_experiment_dir / f"{category_id}__{task.task_id}"

    def _load_latest_task_result(self, task) -> Optional[TaskResult]:
        task_dir = self._get_task_output_dir(task)
        meta_path = task_dir / "meta.json"
        if not meta_path.exists():
            return None
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta_data = json.load(f)
            return TaskResult(
                task_name=meta_data["task_name"],
                success=meta_data["execution_result"]["success"],
                error_message=meta_data["execution_result"].get("error_message"),
                verification_error=meta_data["execution_result"].get("verification_error"),
                verification_output=meta_data["execution_result"].get("verification_output"),
                category_id=task.category_id,
                task_id=task.task_id,
                model_output=None,
                token_usage=meta_data.get("token_usage", {}),
                turn_count=meta_data.get("turn_count"),
                agent_execution_time=meta_data.get("agent_execution_time", 0.0),
                task_execution_time=meta_data.get("task_execution_time", 0.0),
            )
        except Exception as exc:
            logger.warning("Failed to load existing result for %s: %s", task.name, exc)
        return None

    async def _run_single_task(self, task, semaphore: asyncio.Semaphore) -> TaskResult:
        async with semaphore:
            task_start = time.time()
            task_output_dir = self._get_task_output_dir(task)
            task_output_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"[{task.name}] Starting task")

            # Stage 1: Setup (isolated state manager)
            state_mgr = ConcurrentFilesystemStateManager()
            if not state_mgr.set_up(task):
                task_time = time.time() - task_start
                logger.error(f"[{task.name}] State setup failed")
                return TaskResult(
                    task_name=task.name,
                    success=False,
                    error_message="State Duplication Error",
                    category_id=task.category_id,
                    task_id=task.task_id,
                    task_execution_time=task_time,
                )

            # Stage 2: Execute (isolated agent)
            test_dir = task.test_directory

            def config_provider():
                return {"test_directory": test_dir}

            agent_cls = AGENT_REGISTRY[self.agent_name]
            agent = agent_cls(
                litellm_input_model_name=self.litellm_input_model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                mcp_service="filesystem",
                timeout=self.timeout,
                service_config={"test_directory": test_dir},
                service_config_provider=config_provider,
                reasoning_effort=self.reasoning_effort,
                compaction_token=self.compaction_token,
            )

            execution_log_path = task_output_dir / "execution.log"
            if execution_log_path.exists():
                execution_log_path.unlink()

            instruction = self.task_manager.get_task_instruction(task)
            agent_start = time.time()

            try:
                agent_result = await agent.execute(instruction, str(execution_log_path))
            except Exception as e:
                logger.error(f"[{task.name}] Agent execution failed: {e}")
                agent_result = {
                    "success": False,
                    "error": f"agent execution failed: {e}",
                    "output": [],
                }

            agent_time = time.time() - agent_start

            if agent_result.get("litellm_run_model_name"):
                self.litellm_run_model_name = agent_result["litellm_run_model_name"]

            # Save messages.json
            messages_path = task_output_dir / "messages.json"
            self.results_reporter.save_messages_json(
                agent_result.get("output", []), messages_path
            )

            # Stage 3: Verify
            try:
                result = self.task_manager.execute_task(task, agent_result)
            except Exception as e:
                logger.error(f"[{task.name}] Verification failed: {e}")
                result = TaskResult(
                    task_name=task.name,
                    success=False,
                    error_message=str(e),
                    category_id=task.category_id,
                    task_id=task.task_id,
                )

            # Stage 4: Cleanup
            state_mgr.clean_up(task)

            task_time = time.time() - task_start
            result.agent_execution_time = agent_time
            result.task_execution_time = task_time

            # Save meta.json
            meta_path = task_output_dir / "meta.json"
            self.results_reporter.save_meta_json(
                result,
                self._get_model_config_dict(),
                datetime.fromtimestamp(task_start),
                datetime.fromtimestamp(task_start + task_time),
                meta_path,
            )

            status = "PASS" if result.success else "FAIL"
            logger.info(
                f"[{task.name}] {status} (agent: {agent_time:.1f}s, total: {task_time:.1f}s)"
            )
            return result

    async def run_evaluation_async(self, task_filter: str = "all") -> EvaluationReport:
        tasks = self.task_manager.filter_tasks(task_filter)
        logger.info(
            f"Found {len(tasks)} tasks (suite={self.task_suite}, filter={task_filter})"
        )

        pending_tasks = []
        existing_results = []

        for task in tasks:
            existing = self._load_latest_task_result(task)
            retry = (
                existing is not None
                and not existing.success
                and is_retryable_error(existing.error_message)
            )
            if existing and not retry:
                logger.info(f"↩️  Skipping completed task: {task.name}")
                existing_results.append(existing)
            else:
                if retry:
                    task_dir = self._get_task_output_dir(task)
                    if task_dir.exists():
                        shutil.rmtree(task_dir)
                    logger.info(f"🔄 Retrying: {task.name}")
                pending_tasks.append(task)

        logger.info(
            f"Running {len(pending_tasks)} tasks with max_concurrency={self.max_concurrency}"
        )

        semaphore = asyncio.Semaphore(self.max_concurrency)
        tasks = [
            asyncio.create_task(self._run_single_task(t, semaphore))
            for t in pending_tasks
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        new_results = []
        for i, result in enumerate(raw_results):
            if isinstance(result, Exception):
                task = pending_tasks[i]
                logger.error(f"[{task.name}] Unhandled exception: {result}")
                new_results.append(
                    TaskResult(
                        task_name=task.name,
                        success=False,
                        error_message=str(result),
                        category_id=task.category_id,
                        task_id=task.task_id,
                    )
                )
            else:
                new_results.append(result)

        all_results = existing_results + new_results

        report = EvaluationReport(
            model_name=self.model_name,
            model_config=self._get_model_config_dict(),
            total_tasks=len(all_results),
            successful_tasks=sum(1 for r in all_results if r.success),
            failed_tasks=sum(1 for r in all_results if not r.success),
            task_results=all_results,
            tasks_filter=task_filter,
        )

        summary_path = self.base_experiment_dir / "summary.json"
        self.results_reporter.save_model_summary(report, summary_path)

        logger.info(
            f"\n{'='*60}\n"
            f"Results: {report.successful_tasks}/{report.total_tasks} passed "
            f"({report.success_rate:.1f}%)\n"
            f"{'='*60}"
        )

        return report

    def run(self, task_filter: str = "all") -> EvaluationReport:
        return asyncio.run(self.run_evaluation_async(task_filter))
