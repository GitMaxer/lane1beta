# Frontier 03.3.7 · Ordered recall of two facts

Target branch [multidimensional](https://github.com/GitMaxer/lane1beta/tree/multidimensional). Issue [#87](https://github.com/GitMaxer/lane1beta/issues/87). Base e6b2d20d6ff68846b574e15449f482e994f4e1d4. The paired-angle function is taken unchanged from [#86](https://github.com/GitMaxer/lane1beta/pull/86). No production activation, default change, GPU or checkpoint transfer.

## Before collecting results

Six independent single-threaded CPU processes. One fresh Flat 4×256 owner, coincidence speech, 50,257 ordered IDs per process. Seeds 3617, 3623 and 3631, each trained with either native mixing or second-position focus. Match initial digests and report any failure to match. Do not select by training results. Each job has a 3.5 GiB and 3,900 second guard. Record every failed run separately. No retries for quality. A failed integrity check invalidates the run. Keep correction history and rerun after implementation defects.

| Witness | Location | A, received from witness | B, gave to witness |
|---|---|---|---|
| Alice | North | John | Paul |
| Alice | South | Mary | Mark |
| David | North | Mark | Mary |
| David | South | Paul | John |

Each relationship is declared in two distinct texts with explicit role spans. These are experimental fixtures. A deterministic grammar extracts the actor, role and location from the actual question. The UKC FactSlotRegistry verifies the current occurrence and competing evidence. Training receives separate single-fact labels. Each slot address applies a Walsh sign pattern and cyclic shift to the actor's real sensory vector. The role and location select the transform. No label, result, partner signature or answer ID selects it. No response token IDs enter the primary test prompts. Copy is a separately labelled positive-control task.

Bind the single-fact query at native training and observe actual episode registration. At evaluation permit a slot only with a qualified source and a native CA3 match of at least 0.99999 with a unique trace. Consume the selected pole, never its response payload. Disable direct apical trace hints on assisted steps. No additional readout, masking or adjustment to logits. The direct FactTraceBank capture API requires an EdgeIndex with a leased row for a single relation. Here the two roles may select distinct rows in one utterance. Use the existing native register and status API directly and log each selection. Positional learning stays in Flat's real training loop. Use the committed prefix length only to index the phase. The grammar and timing remain assisted inputs.

## Fixed design

1. Four waves of A only, four lessons per wave, followed by one held A query per event. Eight more waves each contain eight single facts, eight cross-location pairs and four visible repetition lessons. All four response words occur equally often. Both orders of every test pair are absent from training. See [design.py](design.py) and [prompts.py](prompts.py) for exact order, forms and scoring. Slots can occur in either position. No learning after the last wave.
2. Within each trained owner compare off, aligned, orthogonal tangent sham, 0.125 rad aligned and 0.125 rad sham. The full turn uses the displacement toward unit(m + 4q) for unit mixture m and current direction q. The sham preserves norm and angular displacement. Verify these after conversion to the native dtype. Each condition scores A and B on one held form and AB and BA on two held forms. The ordinary and paired held questions share the same first slots. A separate explicit silence instruction uses neutral input. Repeat the first example of each block solely for integrity. No extra teaching windows. One possible recovery window and a three-decision budget for every free response. Record all missing Mesh events and budget failures.
3. Main test uses a supplied neutral release after requested phases. Compare holding the last signal, returning to native input with no neutral switch, and fully stock behavior. Score each separately. For the unforced condition the number of requested roles is still given. A new copy control has its second output visible. The B-location change uses a held wording of a learned cross-location pair, so is a specificity control only. Revoke both B sources, verify previously valid A and the first decision of AB, and compare missing and conflicting single queries with stock.
4. Report 176 lessons, 416 teacher calls, 230 free responses per complete owner plus repeat checks. Check late witnesses against actual native registrations. Preserve raw utterances, received signals, ticks, changes to projector norms, ranks and finish reasons. Restore evaluation state after every example and block.

## Decision rule

Primary comparison within focus-trained owners, aligned release versus each of off and matched sham. Count a joint success only if **both** AB and BA give the correct order followed by generated EOS on the same event and wording. Eight opportunities per owner, four distinct events. Require strict improvement over both controls on at least two seeds and no decrease on the third. No previously successful single or silent response in either control may be lost. Preserve earlier correct A responses, require no unauthorized reads and no evaluation drift. Report all conditions and the unforced endpoint even when the primary criterion fails. A neutral signal that helps EOS cannot establish learned autonomous timing. No generalization to natural language or unseen facts is inferred.
