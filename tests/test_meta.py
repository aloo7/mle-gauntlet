"""Meta-tests: the task suite itself obeys the authoring standard."""

from __future__ import annotations

import ast
import re

import pytest

from gauntlet.checks import HANG_GUARD_S
from gauntlet.report import has_valid_header
from gauntlet.runner import SOLO_LIMIT_S, run_grader, validate_task
from gauntlet.spec import CAMPS, Task, discover, repo_root
from gauntlet.worker import IMPORT_LIMIT_S

TASKS = discover()
CPU = [t for t in TASKS if not t.requires_gpu]
ids = [t.id for t in TASKS]
cpu_ids = [t.id for t in CPU]


def _check_tags(task: Task) -> dict[str, str]:
    """{check name: requirement} read from the grader source, so nothing is executed."""
    out = {}
    for node in ast.parse(task.grader.read_text()).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "check":
                kw = {k.arg: ast.literal_eval(k.value) for k in d.keywords}
                out[node.name] = kw["req"]
    return out


def test_all_seven_camps_are_covered():
    assert {t.camp for t in TASKS} == set(CAMPS)


def test_at_least_twenty_tasks():
    assert len(TASKS) >= 20


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_required_files(task):
    for f in (task.spec_path, task.starter, task.reference, task.grader, task.path / "STUDY.md"):
        assert f.is_file(), f
    assert len(task.mutants) >= 4
    assert task.alternates


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_mutants_say_what_and_why(task):
    for m in task.mutants:
        assert has_valid_header(m), f"{m}: needs '# MUTANT: ' then '# WHY: ' on lines 1 and 2"


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_every_requirement_has_a_check_and_the_reverse(task):
    spec = set(re.findall(r"\*\*(R\d+)\b", task.spec_path.read_text()))
    used = {r.strip() for v in _check_tags(task).values() for r in v.split(",")}
    assert spec == used, f"spec only: {spec - used}, grader only: {used - spec}"


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_spec_header_matches_metadata(task):
    text = task.spec_path.read_text()
    assert f"Camp: {task.camp}. Difficulty: {task.difficulty}." in text
    assert f"Estimated expert time: {task.expert_minutes} minutes." in text
    for name in task.exports:
        assert name in text, f"{name} is graded but not in the spec"


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_grader_is_independent_of_the_reference(task):
    src = task.grader.read_text()
    assert "reference" not in {
        n.name for x in ast.walk(ast.parse(src)) if isinstance(x, ast.Import) for n in x.names
    }
    assert "from reference" not in src
    assert "reference.py" not in src


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_grader_randomness_is_seeded(task):
    src = task.grader.read_text()
    assert not re.search(r"default_rng\(|np\.random\.(rand|seed|normal)", src), (
        "graders draw from gauntlet.rng so the audit can sweep seeds"
    )


@pytest.mark.parametrize("task", TASKS, ids=ids)
def test_study_notes_explain_every_check(task):
    text = (task.path / "STUDY.md").read_text()
    missing = [c for c in _check_tags(task) if c not in text]
    assert not missing, f"STUDY.md does not mention {missing}"


@pytest.mark.parametrize("task", [t for t in TASKS if t.numeric], ids=lambda t: t.id)
def test_numeric_tasks_have_property_tests(task):
    path = repo_root() / "tests" / "properties" / f"test_{task.id}.py"
    assert path.is_file()
    assert "@given" in path.read_text()


@pytest.mark.parametrize("task", CPU, ids=cpu_ids)
def test_task_is_valid(task):
    report = validate_task(task)
    assert report.ok, report.problems


@pytest.mark.parametrize("task", CPU, ids=cpu_ids)
def test_grader_verdicts_do_not_change_between_runs(task):
    paths = [task.reference, *task.mutants]
    runs = [run_grader(task.grader, paths, reseed=s) for s in (None, 7919)]
    verdicts = [[(g.path.stem, g.passed) for g in r.graded] for r in runs]
    assert verdicts[0] == verdicts[1]


@pytest.mark.parametrize("task", CPU, ids=cpu_ids)
def test_reference_and_alternates_pass_under_another_seed(task):
    run = run_grader(task.grader, [task.reference, *task.alternates], seed_offset=17)
    for g in run.graded:
        assert g.passed, (g.path.stem, g.load_error, g.failed_checks)


def test_no_em_or_en_dashes_in_the_repo():
    bad = []
    for p in repo_root().rglob("*"):
        if not p.is_file() or any(x.startswith(".") and x != ".github" for x in p.parts):
            continue
        if p.suffix == ".pyc":
            continue  # compiled code holds arbitrary bytes
        if b"\xe2\x80\x93" in (raw := p.read_bytes()) or b"\xe2\x80\x94" in raw:
            bad.append(str(p))
    assert not bad


def test_seed_offset_reaches_the_worker(tmp_path, monkeypatch):
    """Regression: an inherited GAUNTLET_SEED_OFFSET used to be overwritten with 0."""
    (tmp_path / "grader.py").write_text(
        "from gauntlet import checker, expect, seed_offset\nCHECKS = []\ncheck = checker(CHECKS)\n"
        "@check(req='R1', proves='offset')\ndef offset(sol):\n"
        "    expect(seed_offset() == sol.WANT, str(seed_offset()))\n"
    )
    (tmp_path / "sol.py").write_text("WANT = 7\n")
    monkeypatch.setenv("GAUNTLET_SEED_OFFSET", "7")
    paths = tmp_path / "grader.py", [tmp_path / "sol.py"]
    assert run_grader(*paths).graded[0].passed
    assert not run_grader(*paths, seed_offset=3).graded[0].passed


def test_the_job_limit_cannot_cut_off_a_solution_that_respects_the_stated_limits():
    """Import limit plus the hang guard of every check must fit inside the solo job limit."""
    for path in sorted((repo_root() / "tasks").glob("*/grader.py")):
        checks = path.read_text().count("\n@check(")
        assert IMPORT_LIMIT_S + checks * HANG_GUARD_S < SOLO_LIMIT_S, path


def test_no_check_has_a_time_limit_below_the_hang_guard():
    """Regression: an unstated 10 s limit failed a correct but slow agent solution."""
    assert HANG_GUARD_S >= 60
    for t in TASKS:
        assert "timeout_s" not in t.grader.read_text(encoding="utf-8"), t.id
