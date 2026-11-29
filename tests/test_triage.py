"""Every surviving automatic mutant must have been read, and nothing stale may stay in the triage."""

import json

from gauntlet.spec import repo_root


def test_every_survivor_is_explained() -> None:
    results = repo_root() / "results"
    swept = json.loads((results / "automutate.json").read_text(encoding="utf-8"))
    triage = json.loads((results / "automutate_triage.json").read_text(encoding="utf-8"))
    want = {(t, s["line"], s["edit"]) for t, v in swept.items() for s in v["survivors"]}
    have = {(t, s["line"], s["edit"]) for t, v in triage.items() for s in v}
    assert want == have
    assert all(s["reading"] not in ("", "UNREAD") for v in triage.values() for s in v)
