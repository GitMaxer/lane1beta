# Which observations can the knowledge core afford to lose?

[Issue #74](https://github.com/GitMaxer/lane1beta/issues/74) ·
[Receiver 7f2f633](https://github.com/GitMaxer/lane1beta/tree/7f2f63349d0a348148ecf42826e6daf2cab6f6e3) ·
[Panel](../relation_panel/panel.py) · [Results](evidence/summary.json) ·
[Paired reads](evidence/rows.csv) · [Timing samples](evidence/timings.csv)

Two declared groups can repeat one observation. In `train-0-0-giver-0` the
question is “At north archive, who received the docket from Mia?” The teacher
says **Ada**. After swapping both archive contexts, the core answers **Ivy**.
Disclosing that the second report copies the first makes the guarded reader
withhold the answer. Hiding that link restores the same wrong answer. The full
upstream answer, including the 64-D direction, is identical for both disclosures.

This experiment adds an optional read policy to the existing UKC01 and UKC02
research interfaces. Existing callers, source files, stable anchors, sparse
postings, native state and training are unchanged.

## Reproduce

From the repository root on Linux with Python 3.12 and NumPy 2.3.5, run

```sh
python -I -B experiments/knowledge_core_unification/source_lineage/verify.py
```

The runner uses the in-tree receiver modules, limits BLAS threads, runs 19
receiver tests and 30 local tests, then repeats the experiment. No downloads,
checkpoint or GPU are required. UKC02 imports the Unix `resource` module.
Use `--out /path/to/absent-directory` to create a fresh capture. The default
checks the entire CSV byte for byte and all summary fields except runtime
versions, which are reported on drift. Timing is measured again and excluded
from the equality check. The full upstream answer digest includes floating
point outputs, so a change of NumPy or CPU may trigger drift.

## Evidence contract

- Bind a `LineageReader` to one live `KnowledgeCore` or `IndexedKnowledge`.
  Use `reader.observe(evidence, origins=("camera-A",))` to log a direct
  observation. The returned object is the owner's actual `Witness`. Use
  `reader.observe(other, parents=(witness,))` for a derived report. Any
  additional direct roots are combined with the parents' roots.
- Origins are externally supplied, canonical, case-sensitive identifiers.
  A parent must be an earlier, current, bound witness from this scope and
  ledger. Exact replay preserves history. Backfilling origins or revising
  metadata on an existing event is rejected. Replacing or retracting a
  parent invalidates its descendants on the next read, even across sparse
  compaction. Corrections need fresh events.
- `reader.query(scope, cues, target_role)` reviews only `observed` positive
  single-hop answers. Each occurrence in the original proof must retain at
  least two current witnesses of that complete row, in different groups,
  with nonempty, disjoint origin sets. Missing or stale ancestry contributes
  no support. Extra ineligible references may still be present in the
  unchanged upstream audit proof. Never interpret all its references as
  independent. A veto returns a blank `Answer("insufficient_evidence")`.
  Every other upstream status passes through unchanged.
- For each eligible pair, take the union of its roots. A root destroys all
  eligible pairs precisely when it belongs to the intersection of those
  unions. Take the union of these critical sets across required occurrences.
  The result is `Review.critical_origins`. With `require_resilient=True`,
  even an eligible answer is withheld if this set is nonempty. The test
  oracle literally removes all rows citing each root and recalculates support
  on 9,261 ordered triples. This measures survival of the existing proof.
  It cannot predict how unrelated competing answers might change.
- One synchronous owner is assumed. The index stores provenance metadata for
  at most the owner's event capacity. Caps per event are 8 direct parents,
  16 total roots and 32 transitive ancestors. Review allows 64 occurrences
  and 64 references per occurrence, at most 2,016 pair checks each. Ingest
  overflow raises before publication. Review overflow vetoes the answer.
  These limits apply to the additional work after the underlying query.

## Paired A/B and strict sensitivity check

Each cell counts the same 40 one-hop queries on **eight underlying relations**
(24 train fixtures, 12 held wrappers, 4 held inverse combinations). There is
no fitting here. A is the unchanged backend. B adds the disjoint-pair check.
Strict additionally requires survival of any single declared origin loss.

| Intervention | A | B | Strict |
|---|---:|---:|---:|
| clean, independent pair | 40 correct | 40 correct | 40 withheld |
| copy, swapped contexts with disclosed parent | 40 wrong | 40 withheld | 40 withheld |
| shared_true, truthful copy | 40 correct | 40 withheld | 40 withheld |
| overlap, two desks sharing one wire | 40 correct | 40 withheld | 40 withheld |
| rescued, truthful copy plus independent witness | 40 correct | 40 correct | 40 withheld |
| third, three groups with only two roots | 40 correct | 40 correct | 40 withheld |
| resilient, three disjoint roots | 40 correct | 40 correct | 40 correct |
| stale, parent revised and child unchanged | 40 correct | 40 withheld | 40 withheld |
| corrected, child replaced by independent report | 40 correct | 40 correct | 40 withheld |
| unbound, one event bypasses the reader | 40 correct | 40 withheld | 40 withheld |
| hidden_copy, two falsely independent reports | 40 wrong | 40 wrong | 40 withheld |
| hidden_triple, three falsely independent reports | 40 wrong | 40 wrong | 40 wrong |

These counts repeat for seeds 2963 and 2971 with distinct vectors and with
byte-identical person vectors, on both backends. They are repeated controls
on the same fixture. Each run also checks a conflict and a missing relation.
Eight two-hop queries, three unresolved inputs and one negated query are marked
`excluded`. The 2,592 CSV rows cover 12 conditions × 2 seeds × 2 geometries × 54
inputs. UKC01 and UKC02 results are compared before a single paired row is
written. Empty IDs indicate abstention or exclusion. `answer_sha256` covers A.
The teacher scores collected reads separately. Owner evidence, cue receipts,
epochs and anchor hashes are checked before and after the reads.

Warm, alternating-order measurements on the clean, distinct-vector fixture
gave the following microseconds per query on this host. Each backend has 640
pairs. The median paired difference is computed before aggregating.

| Backend | Median A | Median B | Median of B − A |
|---|---:|---:|---:|
| UKC01 | 105.10 | 111.45 | +4.71 |
| UKC02 | 141.70 | 152.94 | +7.68 |

These are local wall-clock samples. They exclude ingestion, cold start and
native inference. The tiny panel cannot establish scaling or energy cost.

## Joint development boundary

This check loses coverage on truthful copies. It cannot authenticate provenance,
assess cue ancestry, detect a hidden common cause, repair false facts, or
qualify a native trace. Treat `fragile` as a reason to seek an independent
measurement. Strict mode rejects every ordinary two-source answer in this panel.

For [RFC-19](https://github.com/GitMaxer/lane1beta/issues/72) and
[ZANO](https://github.com/GitMaxer/lane1beta/pull/73), a useful next experiment
is to compare a fresh environmental observation against a repeated report under
equal budgets. Measure restored coverage and wrong releases separately. Bind
any future native handoff to the current fact slot, read lease and acquired
physical trace. No result here grants execution permission or demonstrates
generated speech.
