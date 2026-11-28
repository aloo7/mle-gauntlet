"""Mechanical mutation of the reference: a second opinion on the hand-written mutants.

Hand-written mutants show the grader catches the bugs its author thought of. Small syntactic edits
of the reference ask the opposite question: what did the author not think of? A survivor is either
an equivalent program or a hole in the grader, and someone has to say which.
"""

from __future__ import annotations

import ast
import copy
import random
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from gauntlet.runner import run_grader
from gauntlet.spec import Task

_COMPARE: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
_BINOP: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mult,
    ast.Mod: ast.FloorDiv,
    ast.LShift: ast.RShift,
    ast.RShift: ast.LShift,
    ast.BitAnd: ast.BitOr,
    ast.BitOr: ast.BitAnd,
}
_SWAP = {
    "max": "min",
    "min": "max",
    "maximum": "minimum",
    "minimum": "maximum",
    "argmax": "argmin",
    "ceil": "floor",
    "floor": "ceil",
    "sum": "mean",
    "sorted": "list",
    "log1p": "log",
    "expm1": "exp",
    "float64": "float32",
    "int64": "int32",
}


@dataclass(frozen=True)
class AutoMutant:
    line: int
    edit: str
    source: str


def _edits(node: ast.AST) -> Iterator[tuple[str, ast.AST | None]]:
    """(description, replacement) pairs for one node. None means delete the statement."""
    if isinstance(node, ast.Compare) and type(node.ops[0]) in _COMPARE:
        new = copy.deepcopy(node)
        new.ops[0] = _COMPARE[type(node.ops[0])]()
        yield f"{ast.unparse(node)} -> {ast.unparse(new)}", new
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOP:
        b = copy.deepcopy(node)
        b.op = _BINOP[type(node.op)]()
        yield f"{ast.unparse(node)} -> {ast.unparse(b)}", b
    if isinstance(node, ast.BoolOp):
        o = copy.deepcopy(node)
        o.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        yield f"{ast.unparse(node)} -> {ast.unparse(o)}", o
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
        yield f"{ast.unparse(node)} -> {ast.unparse(node.operand)}", node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        yield f"{node.value} -> {node.value + 1}", ast.Constant(node.value + 1)
    if isinstance(node, ast.Constant) and type(node.value) is bool:
        yield f"{node.value} -> {not node.value}", ast.Constant(not node.value)
    if isinstance(node, ast.Attribute) and node.attr in _SWAP:
        a = copy.deepcopy(node)
        a.attr = _SWAP[node.attr]
        yield f"{ast.unparse(node)} -> {ast.unparse(a)}", a
    if isinstance(node, ast.Name) and node.id in _SWAP and isinstance(node.ctx, ast.Load):
        yield f"{node.id} -> {_SWAP[node.id]}", ast.Name(_SWAP[node.id], ast.Load())
    if isinstance(node, (ast.Raise, ast.AugAssign, ast.Continue, ast.Break)):
        yield f"delete `{ast.unparse(node)}`", ast.Pass()
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        yield f"delete `{ast.unparse(node)}`", ast.Pass()
    if isinstance(node, ast.If):
        i = copy.deepcopy(node)
        i.test = ast.Constant(False)
        yield f"if {ast.unparse(node.test)} -> if False", i


class _Replace(ast.NodeTransformer):
    def __init__(self, target: int, new: ast.AST) -> None:
        self.target, self.new, self.i = target, new, -1

    def visit(self, node: ast.AST) -> ast.AST:
        self.i += 1
        if self.i == self.target:
            return self.new
        return super().generic_visit(node)


def _walk(node: ast.AST) -> Iterator[ast.AST]:
    """Pre-order, the same order in which _Replace visits."""
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _walk(child)


def _annotations(tree: ast.AST) -> set[int]:
    """Nodes inside type annotations and docstrings: editing them changes nothing."""
    skip: set[int] = set()
    for n in ast.walk(tree):
        roots = [
            getattr(n, "annotation", None),
            getattr(n, "returns", None),
            *([n.value] if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) else []),
        ]
        for r in roots:
            if isinstance(r, ast.AST):
                skip |= {id(x) for x in ast.walk(r)}
    return skip


def generate(source: str, limit: int, seed: int = 0) -> list[AutoMutant]:
    """Up to `limit` single-edit mutants of `source`, sampled with a fixed seed."""
    tree = ast.parse(source)
    skip = _annotations(tree)
    todo = [
        (i, edit, new)
        for i, node in enumerate(_walk(tree))
        if id(node) not in skip
        for edit, new in _edits(node)
        if new is not None
    ]
    random.Random(seed).shuffle(todo)
    out: list[AutoMutant] = []
    for i, edit, new in todo:
        if len(out) == limit:
            break
        node = list(_walk(tree))[i]
        edited = ast.fix_missing_locations(_Replace(i, new).visit(copy.deepcopy(tree)))
        text = ast.unparse(edited)
        if text != ast.unparse(tree):
            out.append(AutoMutant(getattr(node, "lineno", 0), edit, text))
    return out


def survivors(task: Task, limit: int = 60) -> tuple[int, list[AutoMutant]]:
    """(number graded, mutants the grader does not catch)."""
    mutants = generate(task.reference.read_text(encoding="utf-8"), limit)
    left: list[AutoMutant] = []
    with tempfile.TemporaryDirectory(prefix="gauntlet-auto-") as tmp:
        for start in range(0, len(mutants), 10):
            batch = mutants[start : start + 10]
            paths = []
            for k, m in enumerate(batch):
                p = Path(tmp) / f"auto_{start + k}.py"
                p.write_text(m.source, encoding="utf-8")
                paths.append(p)
            run = run_grader(task.grader, paths, fail_fast=True, timeout_s=300)
            left += [m for m, g in zip(batch, run.graded, strict=True) if g.passed]
    return len(mutants), left
