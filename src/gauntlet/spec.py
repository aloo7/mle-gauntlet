"""Task discovery and metadata."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

CAMPS = ("inference", "evaluation", "data", "retrieval", "mlops", "compression", "kernel")
DIFFICULTIES = ("medium", "hard", "frontier")


@dataclass(frozen=True)
class Task:
    """Static description of one task directory."""

    path: Path
    id: str
    title: str
    camp: str
    topic: str
    difficulty: str
    expert_minutes: int
    requires_gpu: bool
    numeric: bool
    exports: tuple[str, ...]

    @property
    def spec_path(self) -> Path:
        return self.path / "TASK.md"

    @property
    def starter(self) -> Path:
        return self.path / "starter.py"

    @property
    def reference(self) -> Path:
        return self.path / "reference.py"

    @property
    def grader(self) -> Path:
        return self.path / "grader.py"

    @property
    def mutants(self) -> list[Path]:
        return sorted((self.path / "mutants").glob("*.py"))

    @property
    def alternates(self) -> list[Path]:
        return sorted((self.path / "alternates").glob("*.py"))


def load_task(path: Path) -> Task:
    """Read `task.toml` in `path`."""
    raw = tomllib.loads((path / "task.toml").read_text(encoding="utf-8"))
    task = Task(
        path=path.resolve(),
        id=str(raw["id"]),
        title=str(raw["title"]),
        camp=str(raw["camp"]),
        topic=str(raw["topic"]),
        difficulty=str(raw["difficulty"]),
        expert_minutes=int(raw["expert_minutes"]),
        requires_gpu=bool(raw.get("requires_gpu", False)),
        numeric=bool(raw.get("numeric", False)),
        exports=tuple(str(x) for x in raw["exports"]),
    )
    if task.id != path.name:
        raise ValueError(f"{path}: id {task.id!r} does not match the directory name")
    if task.camp not in CAMPS:
        raise ValueError(f"{path}: unknown camp {task.camp!r}")
    if task.difficulty not in DIFFICULTIES:
        raise ValueError(f"{path}: unknown difficulty {task.difficulty!r}")
    return task


def repo_root() -> Path:
    """The checkout root (the package is always used from a source checkout)."""
    for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        if (p / "tasks").is_dir() and (p / "pyproject.toml").is_file():
            return p
    raise FileNotFoundError("run gauntlet from inside a checkout of mle-gauntlet")


def discover(root: Path | None = None, only: list[str] | None = None) -> list[Task]:
    """All tasks under `root` (default: tasks/), optionally filtered by id."""
    base = root if root is not None else repo_root() / "tasks"
    found = [load_task(p.parent) for p in sorted(base.glob("*/task.toml"))]
    if only:
        known = {t.id for t in found}
        missing = [x for x in only if x not in known]
        if missing:
            raise ValueError(f"unknown task id: {', '.join(missing)}")
        found = [t for t in found if t.id in only]
    return found
