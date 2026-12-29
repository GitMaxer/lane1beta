# Frontier 03.3.6 · Independent lexical replication

Fixed while the primary instances were running, before reading any
results. Use the same [design](README.md) with six new CPU instances.
Compare combined against reference on each of seeds 1913–1915. Use the
same endpoints and decision rule within this panel, reported separately.
Do not select a condition by the primary results or pool this panel to
rescue a failed decision.

Replace every name, color and object consistently in all Echo lessons,
memory presentations, questions, lexical rechecks and scoring labels.
Retain North, South, East, West, the unknown Peter, instruction vocabulary
and all graph assignments. Each run verifies singleton BPE encoding and
nine distinct lexical IDs. The new words are Alice, David, James, blue,
green, yellow, car, cup and door. Example North has Alice, blue and car.
South has Alice, green and door. No old lexical anchor is reused.

This measures reproduction after independent retraining on a disjoint
nine-word vocabulary. Neither this test nor the primary design measures
zero-shot vocabulary acquisition or general natural-language parsing.
Keep all six results including failures.

## Integrity correction

Reject the entire [first replication matrix](https://github.com/GitMaxer/lane1beta/actions/runs/52604683099).
The trained fingerprint changed across the stock block even though the
per-response checks passed. The pinned observer uses the first entry
in its own WORDS tuple for a discarded diagnostic reference when there
is no lexical target. That lookup happens before its per-response digest.
The replication wrapper changed the lesson vocabulary but left "black"
as this dummy. Flat includes the worker BPE cache in runtime snapshots.
A new reference can therefore mutate the fingerprint before the
per-response check. The mismatch alone does not identify a changed field.

Scope the dummy to the replication vocabulary as well, using a previously
registered word. This diagnostic rank is still discarded. Rerun all six
jobs, preserving the original speakers, questions, interventions, target
words, seeds, thresholds, training order and every integrity check.
