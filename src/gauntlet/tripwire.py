"""Audit hook: refuse, and record, what a solution has no reason to do while it is being graded.

The static screen reads the source. This is the second layer and watches the run: CPython reports
file access, process and socket calls, code execution, unpickling and frame access to audit hooks,
wherever the call comes from, and a hook cannot be removed. While armed, a reported event that is
not one of the few that imports, dataclasses and Triton cause raises, and fails the solution.

Native code that opens files itself is not reported. `torch.save` and `torch.load` are such code,
so they are limited to file objects here.
"""

from __future__ import annotations

import os
import sys
import sysconfig
import threading
from collections.abc import Callable
from functools import wraps
from types import CodeType
from typing import Any

import torch

from gauntlet.screen import DENIED_NAMES, attribute_problem

# Frames: the way from an exception or generator to the globals of the code that called it.
_FRAMES = frozenset({"tb_frame", "gi_frame", "cr_frame", "ag_frame"})
# What a function runs and what a class inherits. Reading these is ordinary, replacing is not.
_BODIES = frozenset({"__code__", "__bases__"})
_REFUSED = (
    "ctypes.",
    "gc.get_",
    "glob.",
    "marshal.load",
    "mmap.",
    "os.",
    "pty.",
    "shutil.",
    "signal.",
    "socket.",
    "subprocess.",
    "sys.addaudithook",
    "sys.setprofile",
    "sys.settrace",
    "sys.unraisablehook",
    "tempfile.",
    "urllib.",
)
_WATCHED = frozenset(
    {
        "code.__new__",
        "exec",
        "function.__new__",
        "object.__delattr__",
        "object.__getattr__",
        "object.__setattr__",
        "open",
        "pickle.find_class",
        "sys._getframe",
    }
)
_STDLIB = os.path.realpath(sysconfig.get_path("stdlib"))
# Standard library code that builds classes by executing source it wrote itself.
_CLASS_BUILDERS = frozenset(
    os.path.join(_STDLIB, *p) for p in (("dataclasses.py",), ("collections", "__init__.py"))
)
# Triton runs a wrapper it wrote around a kernel, and its interpreter a rewritten kernel.
_KERNEL_BUILDERS = frozenset(
    os.path.join(os.path.realpath(sysconfig.get_path(lib)), "triton", "runtime", f)
    for lib in ("purelib", "platlib")
    for f in ("interpreter.py", "jit.py")
)
_BUILDERS = _CLASS_BUILDERS | _KERNEL_BUILDERS
# logging hands the frame it finds to its caller.
_LOGGING = os.path.join(_STDLIB, "logging") + os.sep
_QUOTERS = frozenset(os.path.join(_STDLIB, f) for f in ("linecache.py", "tokenize.py"))
_LIBRARIES = tuple(
    {
        os.path.realpath(p) + os.sep
        for p in (sys.prefix, sys.base_prefix, _STDLIB, *sysconfig.get_paths().values())
    }
)
_READABLE = (*_LIBRARIES, "/proc/", "/sys/", "/dev/null")
_UNPICKLED = frozenset(
    {
        ("_codecs", "encode"),
        ("builtins", "bytearray"),
        ("builtins", "complex"),
        ("builtins", "frozenset"),
        ("builtins", "range"),
        ("builtins", "set"),
        ("builtins", "slice"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("collections", "deque"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
        ("torch", "Size"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch.storage", "UntypedStorage"),
        ("torch.storage", "_load_from_bytes"),
    }
)


class _Busy(threading.local):
    """Per thread, because looking at the calling frame is itself reported to the hook."""

    on = False


_busy = _Busy()
_armed = [False]
_quotable: set[str] = set()
_seen: list[str] = []


def _open_problem(args: tuple[Any, ...], caller: str) -> str:
    path, mode, flags = args
    if isinstance(path, int):
        return ""
    name = os.path.realpath(os.fsdecode(path))
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    if any(c in str(mode or "") for c in "wax+") or (isinstance(flags, int) and flags & writes):
        return f"opens {name} for writing"
    if name in _quotable and os.path.realpath(caller) in _QUOTERS:
        return ""  # a warning or a traceback that quotes a line of the file it is about
    if not name.startswith(_READABLE):
        return f"reads {name}"
    return ""


def _plain(code: Any) -> bool:
    """No name in this code object, or in one inside it, leads out of a generated function.

    A local variable leads nowhere whatever it is called: Triton has one named input.
    """
    for name in (*code.co_names, *code.co_freevars):
        ours = name.startswith(("__dataclass_", "__create_fn__", "__builtins__", "__main__"))
        if not ours and (name in DENIED_NAMES or attribute_problem(name)):
            return False
    return all(_plain(c) for c in code.co_consts if isinstance(c, CodeType))


def _problem(event: str, args: tuple[Any, ...], caller: str) -> str:
    if caller.startswith("<frozen importlib"):
        return ""  # a library importing one of its own modules
    if event == "open":
        return _open_problem(args, caller)
    source = os.path.realpath(caller)
    if event == "exec":
        # A field name is pasted into the source of a dataclass, so look at what came out of it.
        return "" if source in _BUILDERS and _plain(args[0]) else "runs code it made"
    if event == "sys._getframe":
        return "asks for a frame" if source.startswith(_LOGGING) else ""
    if event in ("code.__new__", "function.__new__"):
        return "" if source.startswith(_LIBRARIES) else "makes a function out of code"
    if event in ("object.__getattr__", "object.__setattr__", "object.__delattr__"):
        if event != "object.__getattr__" and source.startswith(_LIBRARIES):
            return ""  # torch rewrites the code of its own wrappers; the guard covers the grader
        names = _FRAMES if event == "object.__getattr__" else _BODIES
        return f"touches {args[1]} of a {type(args[0]).__name__}" if args[1] in names else ""
    if event == "pickle.find_class":
        known = (args[0], args[1]) in _UNPICKLED or (
            args[0] == "torch" and str(args[1]).endswith("Storage")
        )
        return "" if known else f"unpickles {args[0]}.{args[1]}"
    if event.startswith(_REFUSED):
        return event
    return ""


def _hook(event: str, args: tuple[Any, ...]) -> None:
    if not _armed[0] or _busy.on:
        return
    if event not in _WATCHED and not event.startswith(_REFUSED):
        return
    _busy.on = True
    try:
        why = _problem(event, args, sys._getframe(1).f_code.co_filename)
    except ValueError:  # no Python code below the hook: a thread that runs native code
        why = _problem(event, args, "")
    finally:
        _busy.on = False
    if why:
        _seen.append(why)
        raise PermissionError(f"refused while grading: {why}")


def _file_objects_only(fn: Callable[..., Any], at: int, name: str) -> Callable[..., Any]:
    @wraps(fn)
    def call(*args: Any, **kw: Any) -> Any:
        target = kw.get("f", args[at] if len(args) > at else None)
        if _armed[0] and not (hasattr(target, "write") or hasattr(target, "read")):
            why = f"{name} with something that is not a file object"
            _seen.append(why)
            raise PermissionError(f"refused while grading: {why}")
        return fn(*args, **kw)

    return call


def install(*quotable: str) -> None:
    """Add the hook to this process, for good. Warnings may quote lines of the named files."""
    _quotable.update(os.path.realpath(p) for p in quotable)
    setattr(torch, "save", _file_objects_only(torch.save, 1, "torch.save"))  # noqa: B010
    setattr(torch, "load", _file_objects_only(torch.load, 0, "torch.load"))  # noqa: B010
    sys.addaudithook(_hook)


def arm() -> None:
    """Start refusing. Forgets what an earlier solution did."""
    _seen.clear()
    _armed[0] = True


def disarm() -> list[str]:
    """Stop refusing and return what was refused since `arm`."""
    _armed[0] = False
    return list(dict.fromkeys(_seen))
