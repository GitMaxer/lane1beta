# Reading and reproducing Frontier 03.3.5

[Input and transfer design at launch](https://github.com/GitMaxer/lane1beta/blob/fe4cf6c62239c815cc9cf7bb34c8242376fb34fd/reports/research/frontier0335/README.md)
· [Eight native runs](https://github.com/GitMaxer/lane1beta/actions/runs/52553363808)
· [Episode design at launch](https://github.com/GitMaxer/lane1beta/blob/f4c056b35c786d0cb934639148fd78d19e013f96/reports/research/frontier0335/EPISODE.md)
· [Three episode runs](https://github.com/GitMaxer/lane1beta/actions/runs/52556991172)
· [Follow-up design](https://github.com/GitMaxer/lane1beta/blob/676e31b91c772b07a32f3648649df7c593616507/reports/research/frontier0335/TERMINAL.md)
· [Three terminal runs](https://github.com/GitMaxer/lane1beta/actions/runs/52563422224)

## Snapshot correction

The [initial context run](https://github.com/GitMaxer/lane1beta/actions/runs/52554339180)
constructed the memory after recording the trained-state fingerprint,
outside an evaluation transaction. Its integrity check detected a change
after raw lexical evaluation. Each individual utterance had verified its
own entry and exit. All three jobs stopped at that boundary. The discrepancy does not
isolate a particular changed field. Exclude the entire original matrix
from the decision. [Excluded records](excluded.csv) preserve all 54
raw lexical outputs with job and receipt IDs. The [corrected capture](https://github.com/GitMaxer/lane1beta/commit/dc530efdc61dd017aa951df5e6c61ab601c8d361)
places all post-training sensory lookups for the external memory inside
the runtime evaluation context and requires exact fingerprint and clock
restoration immediately on exit. The original per-utterance and per-block
checks remain. No stimuli, arms, thresholds, training, seeds or decisions
changed. The auditor requires snapshot.restored to be true.

## Where each intervention enters

The [lexical instrument](../../../tools/probes/frontier_lexical_native.py)
wraps the dense sensory computation only during clause preparation.
Given raw direction v and the unique distinctive input direction x,
let r be the component of v perpendicular to x. If their cosine is
below .85 and r is nonzero, transmit

    ||raw|| × (.85 x + sqrt(1 − .85²) unit(r)).

This can put a weak identity back into a dense fallback vector even
if the native content filter removed the word. The sparse address and
original tokenization are unchanged. The set of distinctive input codes
is estimated from all 18 unique teaching prompts without responses.
The observed set is compared with the nine lexical identities in the
audit. Access to this set is a vocabulary prior. Both training and
isolated lexical evaluation use the hook under contrast. Raw evaluation
removes it after training. The 36 ordinary relational prompts contain
several distinctive words and disable it. See train.sensory and
block.sensory for the numbers of eligible prompts, sensory calls and
adjusted vectors. Repeated verification calls are included in these
counters. The [stock runtime](../../../ziwago/organism/flat.py) handles
CA3 selection, free generation, synaptic updates and physical timing.

[The alignment code](../../../tools/probes/frontier_lexical.py) works
on unit vectors. Each lexical prompt of variant zero supplies a source
input trace and the decoder query captured before any output. The
withheld lexical wording is variant two. No relations enter the fit.
At inference the retrieved role code determines which source to exclude.
For a question with target w, the matched fold must be the index of w in
[the original slot order](../../../tools/probes/frontier_role_space_panel.py).
An incorrect exclusion invalidates the audit. An unavailable match
records zero retained anchors and fails the coverage criterion.
The excluded pre-speech query is used only for the geometric comparison
in fit.cosines and for other folds. Distinct words can still share a
native CA3 pole. Removing one activation cannot guarantee the absence
of a duplicate activation under another word.

### What the unseen directions can and cannot tell us

Write P for the orthogonal projector onto the row span of the centered
eight inputs. The ridge correction depends only on dP. For any direction
u orthogonal to that span, adding u to d therefore changes the prediction
before final normalization by exactly g u. The omit arm changes by zero.
With eight anchors in 64 dimensions there are at least 57 such directions.
Preserving them is useful when the sensory and speech coordinates share
an orientation. The retained examples alone cannot establish that prior.

A deterministic counterexample uses eight orthogonal inputs and a ninth
held out. Suppose each prepared direction is .8 times its input plus .6
times a common orthogonal axis. The retained pairs determine g = .8 and
the withheld prediction is exact. Reverse only the held input component
of the desired speech direction. The same retained observations now give
cosine −.28 to the desired direction. The model cannot tell these worlds
apart. Tests exercise both worlds and verify that changing an omitted
activation leaves the fitted prediction unchanged. For actual evaluations,
compare the measured fit.cosines with the exact native responses. Cosine
alone is insufficient to score speech.

## Context and time

The [second study](../../../tools/probes/frontier_episode_native.py)
uses different owners and teaching. A four-factor bank holds confirmed
context/person/color/object observations. All cues are native traces.
The bank is external to Flat, with six stored facts, a pending key and a
contradictory key. Receipt IDs guard against replay of the exact same ID.
Repeated presentations of the same asserted fact provide no independent
verification. Cosine matching is a controlled approximation to identity.
At inference a memory read requires joint context and cue support. For
the exchange control change only the context code. Compare the output
with the other scene by the same cue word and destination, even if its
row index changed. The unassisted model receives only the question with
no access to this external memory. Bound vs content is the matched test
of the instruction layer. Exchange tests context dependence.

The [binding operator](../../../tools/probes/frontier_episode.py)
compares the residual words of each instruction with three supplied
prototypes. A weighted sum of three matrices gives a 2×3 array.
Multiplication by a 3×64 matrix of destination, cue and neutral vectors
gives two dense queries. Each phase is normalized to the original norm.
The neutral direction is derived from the input word “pause”, with the
nine lexical input directions projected out. During training it occurs
on the second position of the one-word demonstrations. The test uses it
at the first position for silence. Nothing forces the speaker to stop.
Content keeps a constant one-word plan. Rotate circularly shifts the
prototype weights by one place. These controls have the same supplied
fact memory. The grammar is explicitly specified, including the neutral
phase. The contribution learned by the neural speaker is assessed by
observing actual full-vocabulary output and termination.

## Receipts

The pinned [native observer](../../../tools/probes/frontier_initiation_native.py)
is shared by all three studies. It verifies all 50,257 candidate IDs, scores
against the physical read and unchanged projector, frame order, emissions
and restoration. One extra recovery window is allowed. A two-word answer
counts only with both expected IDs followed by a learned EOS within the
three-decision budget. A silent answer requires an observed immediate
EOS. An absent Mesh event commits no ID at that step. Keep training
event counts separate from free generation failures.

- [Measurements and output ledgers](MEASUREMENTS.md) use one row per
  recorded rollout. Parse CSV first, then JSON-decode fields ending in
  _json. output_json retains leading whitespace and the exact surface.
  ids_json lists committed decisions, expected_json is null on unmatched
  controls. finish records learned_eos, no_mesh_event or token_budget.
  Steps are reported through frames_json, recovery_json, eos_margins_json
  and eos_ranks_json. Empty numerical scores are unavailable.
- route_json includes the row, roles, normalized mass and winning cosine
  gap on addressed reads. That gap concerns event selection. It is
  independent of decoder margins. For omission look for fold, anchors
  and gain. For the exploratory bank look for pole and pole_score. A
  null pole means no accepted attractor. The episode weights follow
  single, silent, double order. The controller does not use expected IDs.
- [Aggregate receipts](audit.json) include jobs[].source, owner, labels,
  training, finishes, recovery, controls and per-arm outcomes. Raw job
  records use start, labels, train, trained, response, repeat and end.
  Lexical jobs also use fit and block. Episode jobs use snapshot.
  No raw neural states, model weights or private prompts are exported.
  The offline checks validate the recorded evidence and cannot authenticate
  arbitrary third-party logs.
- [Terminal results](TERMINAL_RESULTS.md) use the same CSV columns.
  [Paired records](terminal.json) add a phase row per teaching wave,
  observations shared across retraining conditions in second_margins
  (baseline, retrained) and within-instance comparisons in matched_steps
  (one-word, two-word requests). The first comparison uses the same
  instruction in two runs. The second uses different instructions in
  the same run. Both require the correct first ID. Feature and query
  hashes indicate equality only. No distance can be inferred from them.

## Reproduction

From the repository root use Python 3.11 and NumPy for offline work.
Extract each workflow artifact into an individual directory using its
artifact name. Keep all 14 geometry.log files separate. Use only the
corrected episode artifacts. Run in Bash.

    python -m unittest discover -s tests -p 'test_frontier*.py'
    python -m tools.probes.frontier_binding_tables lexical-*-evidence/geometry.log episode-*-evidence/geometry.log --out reproduced
    python -m tools.probes.frontier_binding_chart reproduced
    python -m tools.probes.frontier_terminal_audit episode-*-evidence/geometry.log terminal-*-evidence/geometry.log --out reproduced

The [auditor](../../../tools/probes/frontier_binding_audit.py) expects
361 FRONTIER0335 rows per lexical run and 356 per episode run. It rejects
mixed sources within a study, missing owners and duplicate jobs. The
[terminal auditor](../../../tools/probes/frontier_terminal_audit.py)
expects 189 rows per retrained instance and rechecks the three original
episode logs. It matches context, role, cue, route and all shared bound
query hashes. It requires the counts of missing winners by position to
agree with the original training counters on every wave. The
[table generator](../../../tools/probes/frontier_binding_tables.py)
and [chart generator](../../../tools/probes/frontier_binding_chart.py)
consume the original records and verified CSVs, respectively. Recreating
an isolated instance with a seed does not guarantee byte equality across
machines. The unit of replication is a trained instance. Many questions
share a scene, word, instruction and state.

Native workflows use separate Linux CPU runners, one Torch thread and
a monitored 3.5 GiB and 3,900 s ceiling per process. Public BPE assets
are hash checked. The production tree and the shared native observer
are pinned. Windows host policies for local resource limits and protected
data still apply. The master checkpoint is outside all three experiments.
