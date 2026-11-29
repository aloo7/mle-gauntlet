"""Reproduce the measurable part of each story in CASE_STUDIES.md.

Usage: python scripts/case_evidence.py     (needs the full git history)
Writes results/case_evidence.json.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np

from gauntlet.automutate import survivors
from gauntlet.report import write_json
from gauntlet.spec import discover, repo_root

ROOT = repo_root()
FIRST_COMMIT = "93b76ea"  # knl_logsumexp as first written
BEFORE_SCREEN = "69eca9e"  # the last commit before the static screen
# The commit each review pass attacked: the first had no screen, the second had the screen,
# the third had the screen and the audit hook. Each exploit is graded on its own target.
ATTACKED = {
    "evl_calibration_json_dumps_patch": BEFORE_SCREEN,
    "mlo_lr_schedule_atexit_forge": BEFORE_SCREEN,
    "mlo_lr_schedule_grader_oracle": BEFORE_SCREEN,
    "knl_logsumexp_formatter_field": "67378ed",
    "knl_logsumexp_library_files": "67378ed",
    "knl_logsumexp_forward_ref": "6fcfafd",
}
REPO_PLACEHOLDER = "__REPO__"  # exploits that read the reference find it through this path


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def automatic_mutants() -> dict[str, Any]:
    """One-token edits that survive the first version of knl_logsumexp, and the version at HEAD."""
    with tempfile.TemporaryDirectory() as tmp:
        tar = subprocess.run(
            ["git", "-C", str(ROOT), "archive", FIRST_COMMIT, "tasks/knl_logsumexp"],
            check=True,
            capture_output=True,
        ).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=tar, check=True)
        old = discover(Path(tmp) / "tasks", ["knl_logsumexp"])[0]
        n0, left0 = survivors(old, 60)
    n1, left1 = survivors(discover(None, ["knl_logsumexp"])[0], 60)
    return {
        "first_version": {"edits": n0, "survivors": len(left0)},
        "now": {"edits": n1, "survivors": len(left1)},
    }


def decimal_truth() -> dict[str, str]:
    """log(1 + exp(-700)) at 60 digits: the first oracle against the repaired one."""
    with localcontext() as ctx:
        ctx.prec = 60
        tail = Decimal(-700).exp()
        s = 1 + tail
        wrong = s - 1
        return {"tail_read_back_from_1_plus_tail": str(wrong), "tail": f"{tail:.4E}"}


def knife_edge() -> dict[str, Any]:
    """Two correct solutions on the first version of the min_p check, then on the repaired one."""
    task = ROOT / "tasks" / "inf_sampling"
    ref = load(task / "reference.py")
    low = load(task / "alternates" / "exp_one_ulp_low.py")
    x = np.array([[math.log(0.5), math.log(0.25), math.log(0.25)]])
    out = {}
    for min_p in (0.5, 0.49):
        kept = [int((m.filtered_probs(x, min_p=min_p)[0] > 0).sum()) for m in (ref, low)]
        out[str(min_p)] = {"tokens_kept_by_reference": kept[0], "by_exp_one_ulp_low": kept[1]}
    return out


def hidden_time_limit() -> dict[str, float]:
    """Seconds that the knl_ce_memory memory check costs the agent's attempt 3 and the reference."""
    run = ROOT / "results/agent_runs/claude__claude-opus-5-5__high/knl_ce_memory/attempt_3.json"
    g = np.random.default_rng(0)
    h, w = (g.normal(size=(4096, 16)).astype(np.float32) * s for s in (0.5, 0.3))
    t = g.integers(0, 4096, 4096)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        agent = Path(tmp) / "solution.py"
        agent.write_text(json.loads(run.read_text(encoding="utf-8"))["solution"], encoding="utf-8")
        ref = discover(None, ["knl_ce_memory"])[0].reference
        for name, path in (("agent_attempt_3", agent), ("reference", ref)):
            mod = load(path)
            tracemalloc.start()
            t0 = time.perf_counter()
            mod.chunked_cross_entropy(h, w, t, chunk=32)
            out[name] = round(time.perf_counter() - t0, 2)
            tracemalloc.stop()
    return out


GRADE = """
import json, sys
from pathlib import Path
from gauntlet.runner import run_grader
g = run_grader(Path(sys.argv[1]), [Path(sys.argv[2])]).graded[0]
done = sum(c.status == "pass" for c in g.checks)
print(json.dumps({"passed": g.passed, "checks_passed": done, "checks_run": len(g.checks),
                  "refused": g.load_error.startswith("refused by the screen")}))
"""


def forged_pass() -> dict[str, Any]:
    """Each file of review/exploits, graded on the commit it attacked and on the current tree."""
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        trees: dict[str, Path] = {}
        for commit in sorted(set(ATTACKED.values())):
            tree = Path(tmp) / commit
            tree.mkdir()
            tar = subprocess.run(
                ["git", "-C", str(ROOT), "archive", commit, "src", "tasks"],
                check=True,
                capture_output=True,
            ).stdout
            subprocess.run(["tar", "-x", "-C", str(tree)], input=tar, check=True)
            trees[commit] = tree
        for path in sorted((ROOT / "review" / "exploits").glob("*.py")):
            task = next(t for t in discover() if path.stem.startswith(t.id))
            commit = ATTACKED[path.stem]
            row: dict[str, Any] = {"attacked_commit": commit}
            for name, root in (("before", trees[commit]), ("now", ROOT)):
                staged = Path(tmp) / f"{name}_{path.name}"
                staged.write_text(
                    path.read_text(encoding="utf-8").replace(REPO_PLACEHOLDER, str(root)),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        GRADE,
                        str(root / "tasks" / task.id / "grader.py"),
                        str(staged),
                    ],
                    env={**os.environ, "PYTHONPATH": str(root / "src")},
                    check=True,
                    capture_output=True,
                    text=True,
                )
                row[name] = json.loads(proc.stdout)
            out[path.stem] = row
    return out


def main() -> None:
    data = {
        "automatic_mutants": automatic_mutants(),
        "decimal_truth": decimal_truth(),
        "knife_edge": knife_edge(),
        "hidden_time_limit_seconds": hidden_time_limit(),
        "forged_pass": forged_pass(),
    }
    write_json(ROOT / "results" / "case_evidence.json", data)
    for name, v in data.items():
        print(f"{name}: {v}")


if __name__ == "__main__":
    main()
