"""Run a coding agent on each task, isolated from the answers, and grade what it leaves behind.

Isolation, in order: a fresh directory outside the repository that holds TASK.md and starter.py and
nothing else; a Python environment without this package; and an operating system sandbox that
denies reads of the repository. A probe proves the denial before every attempt.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gauntlet.runner import run_grader
from gauntlet.spec import Task, repo_root

PROMPT = """Solve the engineering task described in TASK.md in the current directory.

starter.py is an existing implementation that does not meet the requirements. Write your solution
to solution.py in the current directory. It is graded automatically against every numbered
requirement in TASK.md, by checks you cannot see. One failed check fails the task. `python` has
NumPy and PyTorch (CPU). solution.py may import those and the parts of the standard library that
compute, not modules that reach files, processes or the interpreter. There is no one to ask, and
no network access is needed. Test your own work before you finish."""

WORK_FILES = ["TASK.md", "starter.py"]


@dataclass(frozen=True)
class Config:
    """One agent configuration."""

    agent: str  # "claude" or "codex"
    model: str
    venv: Path
    timeout_s: float = 1500.0
    attempt_cap_usd: float = 2.0
    effort: str = ""

    @property
    def label(self) -> str:
        return f"{self.agent}__{self.model}" + (f"__{self.effort}" if self.effort else "")


def denied_paths() -> list[Path]:
    """The repository, and everything personal that an agent has no business reading."""
    home = Path.home()
    private = ("work", "KRISEVA_AI", "archive", "Documents", "Desktop", "Downloads", ".ssh", ".aws")
    # Personal instructions and skills would make the result depend on this machine's owner.
    habits = [".agents", ".codex/AGENTS.md", ".codex/skills", ".codex/plugins", ".codex/memories"]
    habits += [".codex/sessions", ".claude/projects", ".claude/CLAUDE.md", ".claude/skills"]
    shell = [".zshrc", ".zprofile", ".zshenv", ".bashrc", ".bash_profile", ".profile"]
    return [repo_root(), *(home / n for n in (*private, *habits, *shell))]


def sandbox_profile(work: Path, denied: list[Path]) -> str:
    """Seatbelt profile. The last matching rule wins, so the order below is the policy."""
    own = work.parent
    home = Path.home()
    writable = [
        work,
        home / ".claude",
        home / ".claude.json",
        home / ".codex",
        home / "Library/Caches",
        Path("/dev"),
        *(Path(p) for p in ("/private/tmp", "/private/var/folders")),
    ]
    rules = ["(version 1)", "(allow default)", '(deny file-write* (subpath "/"))']
    rules += [f'(allow file-write* (subpath "{p}"))' for p in writable]
    rules += [f'(allow file-write* (prefix "{home}/.claude.json"))']
    rules += [f'(deny file-read* file-write* (subpath "{p}"))' for p in denied]
    # Other attempts, finished or running, are answers too. So are assistant scratch directories.
    rules += ['(deny file-read* file-write* (regex #"^/private/tmp/(gauntlet|claude)-"))']
    rules += [f'(allow file-read* file-write* (subpath "{own}"))']
    return "\n".join(rules) + "\n"


def leak_probe(profile: Path, task: Task) -> list[str]:
    """Paths an agent must not read. Returns the ones the sandbox failed to block."""
    secret = [task.reference, task.grader, task.path, *task.mutants[:1]]
    leaks = []
    for p in secret:
        cmd = ["ls", str(p)] if p.is_dir() else ["cat", str(p)]
        r = subprocess.run(
            ["sandbox-exec", "-f", str(profile), *cmd], capture_output=True, check=False
        )
        if r.returncode == 0:
            leaks.append(p.name)
    return leaks


def command(cfg: Config, work: Path) -> list[str]:
    if cfg.agent == "claude":
        cmd = [
            os.environ.get("GAUNTLET_CLAUDE", "claude"),
            "-p",
            PROMPT,
            "--model",
            cfg.model,
            "--safe-mode",
            "--tools",
            "Bash,Read,Edit,Write",
            "--permission-mode",
            "bypassPermissions",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
            "--strict-mcp-config",
            "--max-budget-usd",
            f"{cfg.attempt_cap_usd:g}",
        ]
        return [*cmd, "--effort", cfg.effort] if cfg.effort else cmd
    cmd = [
        os.environ.get("GAUNTLET_CODEX", "codex"),
        "exec",
        "--json",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        # The outer sandbox is stricter than Codex's own, and the two do not nest.
        "--dangerously-bypass-approvals-and-sandbox",
        "-C",
        str(work),
        "-m",
        cfg.model,
    ]
    if cfg.effort:
        cmd += ["-c", f'model_reasoning_effort="{cfg.effort}"']
    return [*cmd, PROMPT]


def scrub(text: str) -> str:
    """Remove what identifies the machine or the account. Task content is left alone."""
    home = str(Path.home())
    text = text.replace(home, "/HOME").replace(Path.home().name, "USER")
    # In JSON text the n of "\n@torch.no_grad" belongs to the escape, not to an address.
    text = re.sub(
        r"(?:(?<=\\[nrt])|(?<![\\\w.+-]))[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,6}\b",
        "EMAIL",
        text,
    )
    text = re.sub(
        r'("(?:session_id|uuid|thread_id|request_id|organization_id|account_id|apiKeySource)"'
        r'\s*:\s*")[^"]*"',
        r'\1REDACTED"',
        text,
    )
    return re.sub(r"\b(sk|key|tok)-[A-Za-z0-9_-]{12,}", "SECRET", text)


def usage(agent: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Tokens, cost and turns as the agent itself reports them. Missing means not reported."""
    out: dict[str, Any] = {"cost_usd": None, "turns": None, "tokens": {}}
    if agent == "claude":
        for e in events:
            if e.get("type") == "result":
                out["cost_usd"] = e.get("total_cost_usd")
                out["turns"] = e.get("num_turns")
                u = e.get("usage") or {}
                out["tokens"] = {k: v for k, v in u.items() if isinstance(v, int)}
                out["end"] = e.get("subtype")
                out["is_error"] = e.get("is_error")
        return out
    for e in events:
        if e.get("type") == "turn.completed":
            for k, v in (e.get("usage") or {}).items():
                out["tokens"][k] = out["tokens"].get(k, 0) + v
            out["turns"] = (out["turns"] or 0) + 1
            out["end"] = "success"
        elif e.get("type") in ("turn.failed", "error"):
            out["end"] = "error"
            out["message"] = str(e.get("message") or e.get("error"))[:300]
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def grade_source(task: Task, source: str) -> dict[str, Any]:
    """Grade solution text in a directory that holds only the grader and that text."""
    with tempfile.TemporaryDirectory(prefix="gauntlet-grade-") as tmp:
        stage = Path(tmp)
        shutil.copy(task.grader, stage / "grader.py")
        (stage / "solution.py").write_text(source, encoding="utf-8")
        g = run_grader(stage / "grader.py", [stage / "solution.py"]).graded[0]
    return {
        "passed": g.passed,
        "load_error": g.load_error,
        "tampered": g.tampered,
        "failed_checks": g.failed_checks,
        "messages": {c.name: c.message for c in g.checks if not c.passed},
        "checks": len(g.checks),
        "grader_sha": sha(task.grader),
    }


def regrade(tasks: list[Task], base: Path) -> tuple[int, list[str]]:
    """Grade saved solutions again with the current grader. Returns (changed, stale attempts).

    An attempt is stale when TASK.md or the starter changed after it ran: the agent solved a
    different task, so its result must be rerun and not reused.
    """
    by_id = {t.id: t for t in tasks}
    changed, stale = 0, []
    for p in sorted(base.glob("*/*/attempt_*.json")):
        row = json.loads(p.read_text(encoding="utf-8"))
        task = by_id.get(row["task"])
        if task is None:
            continue
        if row["spec_sha"] != sha(task.spec_path) or row["starter_sha"] != sha(task.starter):
            stale.append(str(p.relative_to(base)))
            continue
        if not row["solution"]:
            continue
        new = grade_source(task, row["solution"])
        old = row["grade"]
        changed += old["passed"] != new["passed"] or old["failed_checks"] != new["failed_checks"]
        row["grade"] = json.loads(scrub(json.dumps(new)))
        p.write_text(json.dumps(row, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    return changed, stale


def contamination(raw: str) -> list[str]:
    """Paths under the home directory that the agent named, other than its own environment."""
    home = re.escape(str(Path.home()))
    named = set(re.findall(rf"{home}/[\w./+-]+", raw))
    allowed = (".cache/gauntlet-agent-venv", ".local/share/uv/python")
    return sorted(p for p in named if not any(f"/{a}" in p for a in allowed))[:20]


def attempt(cfg: Config, task: Task, k: int, out_dir: Path) -> dict[str, Any]:
    """One isolated attempt. Writes transcript, solution and grade, and returns the summary."""
    denied = denied_paths()
    with tempfile.TemporaryDirectory(prefix="gauntlet-agent-", dir="/private/tmp") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        for name in WORK_FILES:
            shutil.copy(task.path / name, work / name)
        listing = sorted(p.name for p in work.rglob("*"))
        if listing != sorted(WORK_FILES):
            raise RuntimeError(f"work directory is not clean: {listing}")
        profile = Path(tmp) / "sandbox.sb"
        profile.write_text(sandbox_profile(work, denied), encoding="utf-8")
        leaks = leak_probe(profile, task)
        if leaks:
            raise RuntimeError(f"sandbox does not block {leaks}")

        path = f"{cfg.venv}/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
        # Agents run commands through a login shell, which would put the owner's Python first.
        zdot = Path(tmp) / "zdot"
        zdot.mkdir()
        for rc in (".zshenv", ".zprofile", ".zshrc"):
            (zdot / rc).write_text(f"export PATH={path}\n", encoding="utf-8")
        env = {
            "HOME": str(Path.home()),
            "USER": os.environ.get("USER", ""),
            "PATH": path,
            "ZDOTDIR": str(zdot),
            "PYTHONNOUSERSITE": "1",
            "VIRTUAL_ENV": str(cfg.venv),
            "TMPDIR": tmp,
            "CLAUDE_CODE_TMPDIR": tmp,  # its default is a shared directory the sandbox denies
            "LANG": "en_US.UTF-8",
            "TERM": "dumb",
            "OMP_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        t0 = time.time()
        log = Path(tmp) / "events.jsonl"
        timed_out = False
        with log.open("wb") as sink, (Path(tmp) / "stderr.txt").open("wb") as err:
            proc = subprocess.Popen(
                ["sandbox-exec", "-f", str(profile), *command(cfg, work)],
                cwd=work,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=err,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=cfg.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        wall = time.time() - t0
        raw = log.read_text(encoding="utf-8", errors="replace")
        events = []
        for line in raw.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(e, dict):
                events.append(e)
        solution = work / "solution.py"
        grade: dict[str, Any] = {"passed": False, "failed_checks": ["no solution.py"]}
        source = ""
        if solution.is_file() and not solution.is_symlink():
            source = solution.read_text(encoding="utf-8", errors="replace")
            # The grader is copied next to the solution only after the agent has exited.
            grade = grade_source(task, source)
        stderr = (Path(tmp) / "stderr.txt").read_text(encoding="utf-8", errors="replace")

    use = usage(cfg.agent, events)
    touched = contamination(raw)
    row: dict[str, Any] = {
        "task": task.id,
        "agent": cfg.agent,
        "model": cfg.model,
        "effort": cfg.effort,
        "attempt": k,
        "wall_seconds": round(wall, 1),
        "timed_out": timed_out,
        "exit_code": proc.returncode,
        "spec_sha": sha(task.spec_path),
        "starter_sha": sha(task.starter),
        "visible_files": listing,
        "leak_probe": "every answer path denied",
        "home_paths_named_in_transcript": [scrub(p) for p in touched],
        "valid": bool(events) and use.get("end") not in (None, "error") and not use.get("is_error"),
        **use,
        "grade": json.loads(scrub(json.dumps(grade))),
    }
    if timed_out:
        row["valid"] = True  # running out of the stated time is the agent's result, not ours
    if not row["valid"]:
        row["stderr"] = scrub(stderr[-600:])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"attempt_{k}"
    # ASCII escapes keep the transcript exact and keep the repository free of non-ASCII dashes.
    # The account's usage meter is nobody's business.
    kept = [e for e in events if e.get("type") != "rate_limit_event"]
    lines = [json.dumps(e, ensure_ascii=True) for e in kept]
    stem.with_suffix(".transcript.jsonl").write_text(
        scrub("\n".join(lines)) + "\n", encoding="utf-8"
    )
    stem.with_suffix(".json").write_text(
        json.dumps({**row, "solution": source}, indent=1, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return row


def load_rows(base: Path) -> list[dict[str, Any]]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(base.glob("*/*/attempt_*.json"))
        if not p.name.endswith(".jsonl")
    ]


def spent(rows: list[dict[str, Any]]) -> float:
    return sum(float(r.get("cost_usd") or 0.0) for r in rows)


def run(
    cfg: Config, tasks: list[Task], attempts: int, cap_usd: float, jobs: int, base: Path
) -> tuple[int, str]:
    """Run every missing attempt. Returns (attempts run, why it stopped early or "")."""
    todo = [
        (t, k)
        for k in range(1, attempts + 1)
        for t in tasks
        if not (base / cfg.label / t.id / f"attempt_{k}.json").exists()
    ]
    done, stop = 0, ""
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        while todo and not stop:
            # Every attempt in a wave is capped, so the total cannot pass the cap.
            wave, todo = todo[:jobs], todo[jobs:]
            worst = spent(load_rows(base)) + len(wave) * cfg.attempt_cap_usd
            if cfg.agent == "claude" and worst > cap_usd:
                stop = f"the next {len(wave)} attempts could pass the cap of {cap_usd:g} USD"
                break
            futures = [ex.submit(attempt, cfg, t, k, base / cfg.label / t.id) for t, k in wave]
            for f in futures:
                r = f.result()
                done += 1
                verdict = "PASS" if r["grade"]["passed"] else "fail"
                tag = verdict if r["valid"] else "INVALID RUN"
                cost = "" if r["cost_usd"] is None else f" {r['cost_usd']:.2f} USD"
                print(
                    f"{r['task']:<22} attempt {r['attempt']}  {tag:<12}{r['wall_seconds']:>7.0f} s"
                    f"{cost}  {', '.join(r['grade']['failed_checks'])[:90]}",
                    flush=True,
                )
                if not r["valid"]:
                    name = f"attempt_{r['attempt']}.json"
                    (base / cfg.label / r["task"] / name).rename(
                        base / cfg.label / r["task"] / f"invalid_{name}"
                    )
                    stop = f"invalid run: {r.get('message') or r.get('stderr') or r.get('end')}"
    return done, stop
