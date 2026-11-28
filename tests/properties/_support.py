"""Load a task's reference as a module for property tests."""

from __future__ import annotations

from types import ModuleType

from gauntlet.spec import repo_root
from gauntlet.worker import load_module


def reference(task_id: str) -> ModuleType:
    return load_module(repo_root() / "tasks" / task_id / "reference.py", f"_ref_{task_id}")
