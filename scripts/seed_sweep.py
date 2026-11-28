"""Grade every reference and alternate at many seed offsets.

Usage: python scripts/seed_sweep.py [--write] [task ...]
Offsets 0 to 19. With --write the result goes to results/seed_sweep.json.
"""

from __future__ import annotations

import sys

from gauntlet.report import write_json
from gauntlet.runner import run_grader
from gauntlet.spec import discover, repo_root

OFFSETS = 20


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    data, bad = {}, 0
    for t in discover(None, args or None):
        if t.requires_gpu:
            continue
        files = [t.reference, *t.alternates]
        fails = []
        for s in range(OFFSETS):
            for g in run_grader(t.grader, files, seed_offset=s).graded:
                if not g.passed:
                    fails.append(f"{g.path.stem} offset {s}: {', '.join(g.failed_checks)}")
        bad += bool(fails)
        data[t.id] = {"offsets": OFFSETS, "solutions": len(files), "failures": fails}
        print(
            f"{t.id:<22}{len(files)} solutions x {OFFSETS} seeds, {len(fails)} failures", flush=True
        )
        print("".join(f"    {f}\n" for f in fails), end="")
    if "--write" in sys.argv:
        write_json(repo_root() / "results" / "seed_sweep.json", data)
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
