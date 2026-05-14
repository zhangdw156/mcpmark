"""
Concurrent-safe Filesystem State Manager.

Overrides the base FilesystemStateManager to:
1. Skip global os.environ mutations (thread-unsafe)
2. Use uuid4 in backup directory names (avoids PID collisions)
"""

import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from src.base.task_manager import BaseTask
from src.logger import get_logger
from src.mcp_services.filesystem.filesystem_state_manager import FilesystemStateManager

logger = get_logger(__name__)


class ConcurrentFilesystemStateManager(FilesystemStateManager):
    """Thread/async-safe filesystem state manager for concurrent evaluation."""

    def set_up(self, task: BaseTask) -> bool:
        try:
            self._set_dynamic_test_root(task)

            if self.backup_enabled:
                if not self._create_backup(task):
                    logger.error(f"Failed to create backup for task {task.name}")
                    return False

            self.current_task_dir = self.backup_dir

            if hasattr(task, "__dict__"):
                task.test_directory = str(self.current_task_dir)

            return True

        except Exception as e:
            logger.error(f"Failed to set up filesystem state for {task.name}: {e}")
            return False

    def _create_backup(self, task: BaseTask) -> bool:
        try:
            project_root = self._get_project_root()
            backup_root = (project_root / ".mcpmark_backups").resolve()
            backup_root.mkdir(exist_ok=True)

            task_id = f"{task.service}_{task.category_id}_{task.task_id}"
            unique_suffix = uuid.uuid4().hex[:8]
            self.backup_dir = backup_root / f"backup_{task_id}_{unique_suffix}"

            if self.backup_dir.exists():
                shutil.rmtree(self.backup_dir)

            shutil.copytree(self.test_root, self.backup_dir)
            logger.info(f"| ✓ Created backup for task {task.name}: {self.backup_dir}")
            return True

        except Exception as e:
            logger.error(f"Failed to create backup for task {task.name}: {e}")
            return False

    def set_verification_environment(self, messages_path: Optional[str] = None) -> None:
        pass
