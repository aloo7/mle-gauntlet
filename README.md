# mle-gauntlet

![ci](https://github.com/aloo7/mle-gauntlet/actions/workflows/ci.yml/badge.svg)

ML engineering tasks with graders that are proven against planted bugs, and measured against frontier
coding agents.

The brief asked for tasks that are hard for frontier agents. The measurement says that a frontier agent
solves nearly all of them, and that is what this repository reports. What it does prove is the other half of
the problem: that a PASS means something.

A benchmark task is only as good as its grader. Here every grader has to prove itself: it accepts a
reference and at least one correct solution with a different algorithm, it rejects a realistic broken
starter, and it kills every planted bug in `mutants/`. A check that kills nothing fails the build. The
ground truth never comes from the reference: it is Decimal or Fraction arithmetic, PyTorch's own kernels,
brute force enumeration or a closed form.

<!-- begin:validate -->
<!-- end:validate -->

The full matrix of which check kills which bug is in [MUTATION_REPORT.md](MUTATION_REPORT.md)
(`python -m gauntlet validate --write`).

## Results

<!-- begin:headline -->
<!-- end:headline -->

Agents get `TASK.md` and `starter.py` in a fresh sandbox and nothing else; a leak probe runs before every
attempt. Per-task pass rates with intervals, the checks agents fail most, and the reasons are in
[results/DIFFICULTY.md](results/DIFFICULTY.md). Tasks that agents solve every time are labelled
"calibration: easy", not hidden. Raw transcripts are in [results/agent_runs](results/agent_runs).

## Tasks

<!-- begin:tasks -->
<!-- end:tasks -->

## Quick start

```bash
git clone https://github.com/aloo7/mle-gauntlet && cd mle-gauntlet
pip install -e ".[dev]"
python -m gauntlet validate                 # prove every grader against its mutants
python -m gauntlet grade knl_logsumexp tasks/knl_logsumexp/reference.py
python -m gauntlet audit --root review/flawed  # find the planted flaws in five broken tasks
python -m gauntlet automutate knl_logsumexp # one-token mutations of the reference
pytest                                      # meta-tests, cheats, property tests
```

Measuring an agent (needs the Claude Code or Codex command line tool, signed in):

```bash
python -m gauntlet agent-eval knl_logsumexp --agent claude --model claude-opus-5-5 -k 3 --cap 10
python scripts/difficulty.py                # rebuild results/DIFFICULTY.md from results/agent_runs
```

Every number in this repository is written by a script into `results/` and copied into the documents by
`scripts/render_docs.py`; CI fails when they disagree.

## Where to look

| file | what it is |
|---|---|
| [AUTHORING.md](AUTHORING.md) | how a task is designed and what it must prove before it is accepted |
| [review/REVIEWS.md](review/REVIEWS.md) | professional reviews of five deliberately flawed tasks |
| [CASE_STUDIES.md](CASE_STUDIES.md) | bugs the harness caught in this repository's own work |
| [HOW_I_WORK.md](HOW_I_WORK.md) | how coding agents were used, and what stopped them from being trusted |
| `tasks/*/STUDY.md` | the concept, why the naive version fails, what each check proves |
| [EVIDENCE_REPORT.md](EVIDENCE_REPORT.md) | the whole project on one page, with the command behind each number |

## About the author

Ayush Tiwary, founder of KRISEVA AI (defence procurement software). B.Tech in Computer Science from VIT, PG
Diploma in AI-ML and Agentic AI Engineering at IIT Gandhinagar.
[GitHub](https://github.com/aloo7), [LinkedIn](https://www.linkedin.com/in/ayushtiwary7/),
[kriseva.in](https://kriseva.in).

MIT licence.
