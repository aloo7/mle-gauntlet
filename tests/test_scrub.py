"""Transcripts are published, so the scrubber must hide addresses and must keep JSON valid."""

import json

from gauntlet.agents import scrub


def test_addresses_go_and_json_survives() -> None:
    event = {"text": "x\n@torch.no_grad()\ndef f(): ...\nme.too@example.com and a@b.co.in", "n": 1}
    out = json.loads(scrub(json.dumps(event)))
    assert "@torch.no_grad()" in out["text"]
    assert "example.com" not in out["text"]
    assert "b.co.in" not in out["text"]


def test_nested_json_survives() -> None:
    inner = json.dumps(
        {"command": "cat > s.py\n@torch.no_grad()\n# me@example.com\nme@example.com"}
    )
    out = json.loads(json.loads(scrub(json.dumps({"input": inner})))["input"])
    assert "example.com" not in out["command"]
    assert "@torch.no_grad()" in out["command"]


def test_ids_are_hidden() -> None:
    out = json.loads(
        scrub(json.dumps({"session_id": "abc", "uuid": "u", "key": "sk-abcdefghijklmnop"}))
    )
    assert out == {"session_id": "REDACTED", "uuid": "REDACTED", "key": "SECRET"}
