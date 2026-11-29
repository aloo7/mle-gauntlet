---
name: Harness escape
about: A solution forges, skips or influences its own verdict
labels: harness
---

**Task id used:** <!-- the attack should not depend on the task -->

**Static screen:** on / off <!-- run_grader(..., screen=False) turns it off -->

**The solution** (attach the file)

**What it does to the verdict.** Which layer it gets past (screen, audit hook, tamper guard, verdict channel) and what the runner receives.

**Command and output**

```text
$ python -m gauntlet grade <task_id> exploit.py
```
