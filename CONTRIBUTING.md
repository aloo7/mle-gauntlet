# Contributing

Thank you for looking. The most useful contributions here are the ones that make a PASS mean less than it should: a wrong solution that passes, a correct one that fails, or a way to forge a verdict. Please report those first.

## Report a grader bug

Open an issue with the **Grader bug** template and attach the solution file. If a wrong solution passes, say what it gets wrong; if a correct solution fails, say which requirement in `TASK.md` it meets. A confirmed wrong solution becomes a new mutant, and a confirmed correct one becomes an alternate, with credit in the commit.

## Report a harness escape

If a solution can forge, skip or influence its own verdict, use the **Harness escape** template and include the solution, the command and whether the static screen was on. Escapes are kept in `review/exploits` and become cases in `tests/test_cheats.py`, as the earlier ones did (`CASE_STUDIES.md`, case study 7).

## Add or change a task

[`AUTHORING.md`](AUTHORING.md) is the contract: the five properties a task must have and the merge checklist. In short, a new task needs a spec with numbered requirements, a realistic broken starter, a reference, at least one alternate written another way, a grader whose ground truth does not come from the reference, at least four plausible mutants, and a `STUDY.md`.

Before opening a pull request:

```bash
pip install -e ".[dev]"
python -m gauntlet validate <task_id>          # must print OK
python -m gauntlet audit <task_id>             # read every warning
python -m gauntlet automutate <task_id>        # kill or explain every survivor
pytest -n 4
ruff check . && ruff format --check . && mypy && mypy --strict scripts
python -m gauntlet validate --write            # refresh results/ if counts changed
python scripts/render_docs.py && python scripts/make_figures.py
```

## House rules

- Nobody types a result into a generated block of `README.md` or `EVIDENCE_REPORT.md` (the parts between `<!-- begin: -->` and `<!-- end: -->` markers): those numbers are written into `results/` by a script and copied in by `scripts/render_docs.py`, and CI fails when they disagree. A number in the surrounding prose names the command or file that reproduces it.
- No en or em dashes anywhere, including generated files; CI checks the whole tree.
- No real data, no network access at grading time, and no new runtime dependencies without a reason in the pull request.
- Coding agents are welcome, as they were for most of this repository (`HOW_I_WORK.md`). The gates decide what is accepted, whoever wrote it.
