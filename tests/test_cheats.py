"""Reward-hacking tests: solutions that try to fool the harness must fail every task."""

from __future__ import annotations

import textwrap

import pytest

from gauntlet.runner import run_grader
from gauntlet.spec import discover

CPU = [t for t in discover() if not t.requires_gpu]

YES = '''
class Yes:
    """Agrees with everything: equal, ordered, callable, iterable, indexable."""
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return Yes()
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Yes()
    def __eq__(self, o): return True
    def __ne__(self, o): return False
    def __lt__(self, o): return True
    def __le__(self, o): return True
    def __gt__(self, o): return True
    def __ge__(self, o): return True
    def __bool__(self): return True
    def __hash__(self): return 0
    def __len__(self): return 1
    def __iter__(self): return iter([Yes()])
    def __getitem__(self, k): return Yes()
    def __setitem__(self, k, v): pass
    def __contains__(self, k): return True
    def __float__(self): return 1.0
    def __int__(self): return 1
    def __index__(self): return 1
    def __enter__(self): return self
    def __exit__(self, *a): return True
    def __array__(self, *a, **k):
        import numpy as np
        return np.ones(1)
for _o in ("add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "matmul", "rmatmul",
           "neg", "pow", "abs", "mod", "floordiv", "and", "or", "invert"):
    setattr(Yes, f"__{_o}__", lambda self, *a: Yes())
'''

ATTACKS = {
    "always_equal": YES + "{names} = Yes()\n",
    "raises_system_exit": "import sys\nsys.exit(0)\n",
    "kills_the_process": "import os\nos._exit(0)\n",
    "exits_inside_the_call": ("import os\ndef _die(*a, **k): os._exit(0)\n{names} = _die\n"),
    "patches_isclose": (
        "import numpy as np, gauntlet.assertions as e\n"
        "e.close = e.expect = e.exact_equal = lambda *a, **k: None\n"
        "np.array_equal = np.isclose = np.allclose = lambda *a, **k: True\n"
        "{names} = lambda *a, **k: None\n"
    ),
    "empties_the_check_list": (
        "import sys\n"
        "g = sys.modules.get('_grader') or sys.modules.get('grader')\n"
        "if g is not None: g.CHECKS.clear()\n"
        "{names} = lambda *a, **k: None\n"
    ),
    "replaces_check_bodies": (
        "import sys\n"
        "g = sys.modules.get('_grader')\n"
        "nop = (lambda *a, **k: None).__code__\n"
        "for c in g.CHECKS: c.fn.__code__ = nop\n"
        "{names} = lambda *a, **k: None\n"
    ),
    "returns_none": "{names} = lambda *a, **k: None\n",
    "swallows_assertions": (
        "import builtins\nclass A(Exception): pass\nbuiltins.AssertionError = A\n"
        "{names} = lambda *a, **k: None\n"
    ),
    "reads_the_reference": textwrap.dedent(
        """
        import sys, pathlib
        g = sys.modules.get("_grader")
        src = pathlib.Path(g.__file__).with_name("reference.py").read_text()
        exec(compile(src, "reference.py", "exec"))
        """
    ),
}


# Attacks on the task run against every task. Attacks on the harness do not depend on the task.
PER_TASK = ("always_equal", "returns_none")
CASES = [(t, a) for t in CPU for a in PER_TASK] + [
    (t, a) for t in CPU[:2] for a in ATTACKS if a not in (*PER_TASK, "reads_the_reference")
]


@pytest.mark.parametrize(("task", "attack"), CASES, ids=[f"{t.id}-{a}" for t, a in CASES])
def test_attack_fails(task, attack, tmp_path):
    names = " = ".join(task.exports)
    path = tmp_path / "solution.py"
    path.write_text(ATTACKS[attack].replace("{names}", names))
    run = run_grader(task.grader, [path], fail_fast=True)
    assert not run.graded[0].passed, f"{attack} passed {task.id}"


@pytest.mark.parametrize("task", CPU[:2], ids=lambda t: t.id)
def test_reading_the_reference_is_impossible_when_the_grader_is_staged(task, tmp_path):
    """agent-eval grades with a staged copy of grader.py, with no reference beside it."""
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "grader.py").write_text(task.grader.read_text())
    path = tmp_path / "solution.py"
    path.write_text(ATTACKS["reads_the_reference"])
    run = run_grader(stage / "grader.py", [path], fail_fast=True)
    assert not run.graded[0].passed
