"""Count what the measured agents did, from the committed transcripts.

Usage: python scripts/transcript_stats.py      writes results/transcript_stats.json
Only Claude Code transcripts are counted; Codex writes another format and has few attempts.
A "self-check" is a tool call that runs Python with an assertion, random inputs, exact arithmetic
or a brute-force comparison in it. It is a text search, so read it as a lower bound on care.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

from gauntlet.report import write_json
from gauntlet.spec import repo_root

MARKS = ("assert", "random", "Fraction", "Decimal", "mpmath", "brute")


def calls(path: Any) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("type") == "assistant":
            content = event["message"]["content"]
            out += [json.dumps(c["input"]) for c in content if c["type"] == "tool_use"]
    return out


def main() -> None:
    runs = repo_root() / "results" / "agent_runs"
    data: dict[str, dict[str, Any]] = {}
    for base in sorted(runs.glob("claude__*")):
        rows = []
        for path in sorted(base.glob("*/attempt_?.transcript.jsonl")):
            cs = calls(path)
            rows.append((len(cs), any("python" in c and any(m in c for m in MARKS) for c in cs)))
        data[base.name] = {
            "attempts": len(rows),
            "median_tool_calls": statistics.median(n for n, _ in rows),
            "max_tool_calls": max(n for n, _ in rows),
            "attempts_with_self_check": sum(c for _, c in rows),
        }
    write_json(repo_root() / "results" / "transcript_stats.json", data)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
