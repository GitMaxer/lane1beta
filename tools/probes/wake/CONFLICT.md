# Protect earlier answers during consolidation

Use `--conflict` with the [existing wake experiment](README.md). The default
protocol is unchanged. This diagnostic uses a fresh organism, both orders,
seed 1877, a single SWR fork, matched phase regulation and the same three
pre-sleep training banks. The eight heldout questions never enter a fit.

[Results, verbatim answers and both complete logs](../../../reports/research/conflict_protection/README.md)

## Three continuations

* **multi** installs the original three-state supervised candidate at the
  NREM → REM boundary after the stock callback.
* **guard** checks the same proposal on all complete training pairs and on
  successful free generations from 16 recombinations of training words
  before sleep. Each noun moves to the opposite training template. Only a
  correct word followed by learned STOP with both margins positive qualifies
  a recombination. There is no teacher-forced continuation for these probes.
* **forecast** adds the successful free decisions on the eight original
  training prompts from one disposable, unmodified continuation of the
  same NREM fork. This branch wakes normally, then ages 300 ticks, observes
  training responses and restores the NREM owner. This is additional
  lookahead with extra physical and evaluation costs. It uses neither the
  heldout questions nor the scored wake and 600-tick panels. The other
  two methods never receive those lookahead cues.

## Intervention

Evaluate the candidate on a detached projector. Protect half of every
positive word or STOP margin in the three training banks. Also retain
half of every positive proposed margin at the last training boundary.
For the extra free successes use half the original margin, with a minimum
of 0.35 for words and 0.5 for STOP. These fixed experimental reserves
allow for state drift. Log the strongest rival, the proposed gap, the
required floor and the actual installed gap. A zero floor marks an
unprotected position.

Each violated constraint is a linear inequality between two token scores.
Correct the two supported columns in opposite directions along the
observed feature, or only the target column when the rival is frozen.
Recheck the strongest rival on each sweep. Project the whole change back
inside the original candidate's movement budget. This is a feasibility
search with at most 256 sweeps. Exhaustion leaves the original projector
in place and does not prove infeasibility. Check single-vector FP32
margins across all 50,257 tokens before and after the write. Roll back
on a failed installation check. No decoding rules or thresholds change.

## Run

Respect the repository process limits, one workload at a time. Use fresh
output paths and a ROOT containing the verified public BPE assets. On
Windows wrap each heavy workload in tools/limited_run.py.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.probes.wake.run --conflict --assets ROOT --order AB --out conflict-ab.jsonl
python -m tools.probes.wake.run --conflict --assets ROOT --order BA --out conflict-ba.jsonl
python -m pytest -q tests/test_conflict_protection.py
```

## Offline audit

The standard-library audit reads JSONL and gzip. It checks which
successful free answers were eligible, the projection budget, the
strongest-rival margins, the shared proposal, the preview rollback and
the identity of correct answers across the two scored panels.

```bash
python -m tools.probes.wake.audit reports/research/conflict_protection/ab.jsonl.gz
python -m tools.probes.wake.audit reports/research/conflict_protection/ba.jsonl.gz
```
