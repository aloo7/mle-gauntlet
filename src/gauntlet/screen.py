"""Static screen: refuse a solution that reaches outside its own job before it runs.

Checks need to share a process with the solution, because they observe in-place mutation, RNG
state, callbacks, autograd and peak allocations. Code that shares a process can forge a verdict if
it can reach the interpreter, so a solution is parsed first and refused when it imports a module
that touches files, processes or interpreter internals, or names an attribute that leads to one.

This raises the bar. It is not a security boundary: run untrusted code in a container as well.
"""

from __future__ import annotations

import ast


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Modules a solution may import. The tasks need numpy, torch, triton and pure computation.
ALLOWED_ROOTS = _words(
    """__future__ abc array base64 binascii bisect cmath collections concurrent contextlib copy
    dataclasses datetime decimal difflib enum fractions functools hashlib heapq hmac io
    itertools json logging math numbers numpy operator queue random re secrets statistics
    string struct textwrap threading time torch triton types typing typing_extensions
    unicodedata uuid warnings weakref zlib"""
)
# Modules a solution may import only for these names.
LIMITED: dict[str, frozenset[str]] = {
    "sys": _words(
        """byteorder float_info float_repr_style getrecursionlimit getsizeof maxsize maxunicode
    platform setrecursionlimit version_info"""
    ),
    "os": frozenset({"cpu_count"}),
    "gc": frozenset({"collect", "disable", "enable", "isenabled"}),
}
DENIED_NAMES = _words(
    """__builtins__ __file__ __import__ __loader__ __spec__ breakpoint compile eval exec
    globals input locals open"""
)
# Attribute names that lead to the interpreter, to files, or to another module's internals.
DENIED_ATTRIBUTES = _words(
    """DataSource FileIO SourceFileLoader TorchDispatchMode TorchFunctionMode _C _builtins
    _ctypes _getframe _os _python_dispatch _sys ag_frame atexit attrgetter builtins classes
    cpp_extension cr_frame ctypes ctypeslib distributed f2py f_back f_builtins f_globals
    f_locals fromfile gc genfromtxt gi_frame hub importlib inspect linecache load_library
    loadtxt marshal memmap methodcaller mro multiprocessing open open_code open_memmap os
    overrides pickle savetxt serialization signal subprocess sys tb_frame tofile traceback"""
)
# Denied only under one library: `self.load()` is fine, `np.load()` reads a file.
DENIED_UNDER: dict[str, frozenset[str]] = {
    "numpy": frozenset({"load", "save", "savez", "savez_compressed"}),
    "torch": frozenset({"package"}),
}
# Switches that a solution may set on a library.
SETTABLE = ("torch.backends.",)

_DATA_MODEL = {n for t in (int, float, complex, str, bytes, list, dict, set, tuple) for n in dir(t)}
ALLOWED_DUNDERS = (
    _words(
        """__annotations__ __array__ __array_function__ __array_interface__ __array_ufunc__
    __bool__ __call__ __cause__ __class__ __context__ __copy__ __deepcopy__ __del__
    __delete__ __delitem__ __doc__ __enter__ __exit__ __get__ __getattr__ __iter__ __len__
    __matmul__ __name__ __new__ __next__ __notes__ __post_init__ __qualname__ __reversed__
    __rmatmul__ __set__ __setitem__ __slots__ __suppress_context__ __torch_function__
    __traceback__ __version__"""
    )
    | {n for n in _DATA_MODEL if n.startswith("__")}
) - {
    "__dict__",
    "__getattribute__",
    "__subclasshook__",
    "__reduce__",
    "__reduce_ex__",
    "__getstate__",
}
STAR_IMPORTS = frozenset({"math", "cmath", "typing"})


def attribute_problem(name: str) -> str:
    """Why this attribute name is refused wherever it appears, or an empty string."""
    if name in DENIED_ATTRIBUTES:
        return f"attribute {name}"
    if name.startswith("__") and name.endswith("__") and name not in ALLOWED_DUNDERS:
        return f"attribute {name}"
    return ""


class _Screen(ast.NodeVisitor):
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.modules: dict[str, str] = {}  # local name -> library it was imported from
        self.limited: dict[str, str] = {}  # local name -> sys, os or gc
        self.excused: set[int] = set()  # Name nodes that are the root of an allowed access

    def refuse(self, node: ast.AST, why: str) -> None:
        self.problems.append(f"line {getattr(node, 'lineno', 0)}: {why}")

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            root = a.name.split(".")[0]
            local = a.asname or root
            if a.name in LIMITED:
                self.limited[local] = a.name
            elif root not in ALLOWED_ROOTS:
                self.refuse(node, f"import {a.name}")
            else:
                self._path(node, a.name.split(".")[1:])
                self.modules[local] = root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        root = module.split(".")[0]
        if module in LIMITED:
            for a in node.names:
                if a.name not in LIMITED[module]:
                    self.refuse(node, f"from {module} import {a.name}")
            return
        if node.level or root not in ALLOWED_ROOTS:
            self.refuse(node, f"from {'.' * node.level}{module} import")
            return
        self._path(node, module.split(".")[1:])
        for a in node.names:
            if a.name == "*":
                if module not in STAR_IMPORTS:
                    self.refuse(node, f"from {module} import *")
            else:
                self._path(node, [a.name])
                if a.name in DENIED_UNDER.get(root, ()):
                    self.refuse(node, f"from {module} import {a.name}")
                self.modules[a.asname or a.name] = root

    def _path(self, node: ast.AST, parts: list[str]) -> None:
        for part in parts:
            why = attribute_problem(part)
            if why:
                self.refuse(node, why)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base = node.value
        if isinstance(base, ast.Name) and base.id in self.limited:
            module = self.limited[base.id]
            if node.attr not in LIMITED[module]:
                self.refuse(node, f"{module}.{node.attr}")
            self.excused.add(id(base))
            return
        if node.attr == "__dict__" and isinstance(base, ast.Name) and base.id == "self":
            return
        why = attribute_problem(node.attr)
        if why:
            self.refuse(node, why)
        else:
            library = self.modules.get(self._root(base), "")
            if node.attr in DENIED_UNDER.get(library, ()):
                self.refuse(node, f"{library} attribute {node.attr}")
            if library and not isinstance(node.ctx, ast.Load):
                target = ast.unparse(node)
                if not target.startswith(SETTABLE):
                    self.refuse(node, f"assigns to {target}, which belongs to {library}")
        self.generic_visit(node)

    @staticmethod
    def _root(node: ast.expr) -> str:
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else ""

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in DENIED_NAMES:
            self.refuse(node, f"name {node.id}")
        elif isinstance(node.ctx, ast.Del) and node.id in ("getattr", "setattr", "delattr"):
            self.refuse(node, f"deletes {node.id}")
        elif node.id in self.limited and id(node) not in self.excused:
            self.refuse(node, f"{self.limited[node.id]} used as a value")

    def visit_Call(self, node: ast.Call) -> None:
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id == "vars":
            args = node.args
            if not (len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id == "self"):
                self.refuse(node, "vars of something other than self")
        self.generic_visit(node)

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        self._path(node, list(node.kwd_attrs))
        self.generic_visit(node)


def problems(source: str) -> list[str]:
    """Every reason to refuse this source, or an empty list. A syntax error is the loader's job."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    screen = _Screen()
    # Imports first, so a name is known as a module wherever the import statement sits.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            screen.visit(node)
    found = list(screen.problems)
    screen.problems = []
    for child in tree.body:
        screen.visit(child)
    return list(dict.fromkeys([*found, *screen.problems]))
