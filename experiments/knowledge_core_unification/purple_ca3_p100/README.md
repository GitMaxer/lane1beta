# P100: ordered source-role eligibility before CA3 completion

**Experimental detached shadow, no runtime/default/authority change.**
Pinned multidimensional: `68afe63bb39dbf103883fd277a3244ce8cdf4de4`.
Purple starting ref: `8ec102dbf54180a08823b97800f190c375388e8f`.
Native runtime SHA-256: `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`.
CPU, official GPT2 BPE, 4×256 native owner, seed7193, exact P89 postA checkpoint.
No B, GPU, actual retraining in this experiment, or scope authority granted.

## Hypothesis
P89/P95/P98/P99 indicate an early CA3 collision: different ordered source
occurrences may have nearly identical write vectors, then physical cleanup
materializes the same rows. P89's reverse pairs have distinct ordered source
and raw q before the first registration but all six merge under .985. P98
showed that some co-present pole aggregates fall below .985 and some select
other native rows. Mere row separation cannot guarantee correct access; it
must constrain retrieval before the native aggregation.

The experiment creates an **ordered source/request-role scoped shadow** from
actual P89 writes. The finite grammar accepts an explicitly presented, single
ordered relation and recognized request role. The key is owner + ordered
source subject/action/relation/object + request role. Exact source occurrence
and role are parsed from prompt text, never from response target IDs, output
scores, or teacher task labels. The finite nine request forms match the
known corpus grammar; this is exploratory literal scope qualification, **not**
independent paraphrase/natural-language role learning.

The detached writer uses actual native `ReadoutBanks._imprint_ca3_pole`
arithmetic on either a new empty subset or the single same-scope row. Native
.985 merge retained; if changed q is below .985 for the same scope the new
write is refused rather than silently remapped. Exact receipt replays are
idempotent; inconsistent replay, capacity and owner/scope mismatches refuse.
Native teacher content is used only in the ordinary training SDR arithmetic.
A source-only SDR arm omits the response content entirely. Neither arm
manufactures a native episode trace or fact authority.

For a new query, independently parse whole presented source+request; restrict
native cleanup to its observed candidate rows before normal native clause
selection. `ReadoutMath.clean_up_stimulus_in_ca3_attractor` receives the actual
raw q/SDR and recent poles. No artificial cue, no target/score injection,
no lowered native .12/.25/.28/.985 thresholds. Full runtime remains stock
except scoped cleanup inside the disposable evaluation context. The candidate
does not modify stock W, native bank, native trace storage or apical resolver;
native reverse lookup runs against actual stock bank. Unobserved and ambiguous
scope does not take this experimental route, preserving stock behavior (and
its known false emissions, not presenting them as valid).

## Frozen historical component replay
- 36/36 actual stock native writes have exact pre/post pole hashes and selected
  row, SDR/pole/salience values; all four final native Bank tensors equal exact
  postA checkpoint bytes.
- All 160 actual stock cleanup calls reproduced exact candidate scores, vectors,
  top row and telemetry using captured q/SDR and actual empty recent-pole state.
- Scope bank: 12 append, 16 same-scope merges, 8 divergent same-scope q refusals;
  8 stock rows vs 12 isolated scoped rows. 6/6 first-wave reversed source-role
  pairs split while retaining both first written q bytes; native stock merges
  all six. Cosines .999532–.999764. 28/28 admitted receipt duplicates leave bank
  exact; unrelated old row tensors never overwritten. Global candidate IDF
  still changes with usage, so old score preservation is not inferred.
- 36/36 known prompt scopes have >=.25 native clause candidate in both normal
  and source-only SDR arms; relevant row passes unchanged .985 when its
  returned singleton vector is numerically resolved in shadow bank.
  This is self-coordinate qualification, **not independent raw-input apical
  evidence**. All 39 unknown/ambiguous scopes (84 cleanup calls) refuse the
  detached route, and separate 36 asserted wrong-direction and 36 wrong-owner tests
  on known probes refuse. Five actual known-scope multipole cases can select a single
  eligible candidate on captured coordinates. No native aperture granted.

Matched control scoring actual 76 known-scope cleanup calls with same native
arithmetic and q/SDR. Highest candidate among observed clauses, NOT counterfactual
Flat invocation reconstruction:

| Candidate pool | First clause correct (>=.25) | Highest observed correct | Reverse selected row lists distinct |
|---|---:|---:|---:|
| Unrestricted 12-row bank | 6/36 | 11/36 | 2/18 |
| Role-only | 15/36 | 18/36 | 2/18 |
| Unordered source endpoints+role | 15/36 | 18/36 | 2/18 |
| Ordered source+role | 36/36 | 36/36 | 18/18 |

The 36/36 scoped read identity is expected under the exact single-row source
grammar; the informative additional check is that actual native geometric
cleanup passes its own threshold, not a bypass. No claim for novel sources.

## P100 native live A: paired exact current owner, first source pair+controls
Fixed indices 0,3,6,9,12,15,1,4,7,10,13,16,36,73,74; 15 each stock and scoped,
full-vocab native greedy max16, no multi-hop, no extra windows, no release
adaptation. Stock replay 15/15 exact historical output, physical ticks,
full score and read-feature hashes. All 30/30 exact post-probe owner/W/clock
restores; 277 actual physical ticks (151 stock,126 scoped), not counting
offline component replay. Actual source-only prompts, no target during native
evaluation; posthoc scoring separate.

| Actual first source-pair live measure | Stock | Scoped |
|---|---:|---:|
| Known full exact answer + EOS | 0/12 | 0/12 |
| Correct first target | 0/12 | 0/12 |
| Premature EOS | 0/12 | 6/12 |
| Eventless terminal | 1/12 | 0/12 |
| Reverse first decoder q distinct | 0/6 | 6/6 |
| Reverse first full 50,257-score vector distinct | 1/6 | 6/6 |
| Reverse first-selected token distinct | 0/6 | 2/6 |
| Actual native apical cues | 0 | 0 |

9/12 known candidates change first decoder q, full scores and physical path;
6/12 change output. The single no-event recovery merely becomes premature EOS,
not a semantic rescue. Three unsupported controls preserve stock full scores,
physical path and output exactly, but all still emit false content.
Baseline has no prior correct positive in this first-pair panel; positive old
retention cannot be qualified here.

## P100B: independently declared full second source-pair retention follow-up

After panel A, freeze the **entire** second observed source-pair panel
(indices18–35, all three roles × both directions × three request forms),
without changing the mechanism or selecting results. This includes all six
previously exact P89 positives. Same actual checkpoint/seed/stock model,
same native entry point and settings, new isolated process. This is a
follow-up retention panel, not preregistered before P100A. Native stock parity
18/18 exact against historical P89 receipts. All 36/36 owner/W/clock restores,
349 actual physical ticks (184 stock,165 scoped).

| Actual second-pair live measure | Stock | Scoped |
|---|---:|---:|
| Known full exact answer + EOS | 6/18 | 3/18 |
| Previously exact answers retained | 6/6 | 3/6 |
| First correct target | 18/18 | 15/18 |
| Eventful first | 18/18 | 15/18 |
| Eventless terminal | 4/18 | 3/18 |
| Premature EOS | 0/18 | 0/18 |
| Reverse first decoder q distinct | 0/9 | 9/9 |
| Reverse first full score distinct | 0/9 | 9/9 |
| Reverse first-selected token distinct | 0/9 | 0/9 |
| Native apical cue | 0 | 0 |

All three losses are previously exact reverse-role prompts (indices27–29),
now terminated with no selected token after a genuine missing physical event.
The other three previously exact positives (21–23) retained. Four previously
eventless terminals become eventful wrong-content EOS completion, no exact
acquisition rescue. 14/18 known candidates change actual first decoder q,
full scores and physical path; 7/18 change output. No new exact answer.

**Combined live P100A+B:** 66 native calls, 626 physical ticks, 66/66 exact
owner/W/clock restores, 33/33 stock exact historical token/score/feature/tick
parity. Known exact 6/30→3/30. Reverse-pair first decoder q distinct
0/15→15/15 and full-vocabulary score distinct 1/15→15/15; first selected
token distinct only 0/15→2/15 (no new correct first target in the first
source group). No native apical cue, no automatic trace or source authority.
Three unsupported queries remain exact false stock emissions.

## Decision and next falsifiable experiment
**Reject this read-only retrofit.** The source-conditioned physical distinction
is real, but it does not yield semantic gain or protect previously acquired
answers. The stock motor W was trained on the previously merged geometry;
new coordinate selection changes physical inputs at inference while W stays
fixed. This is a geometry–readout compatibility failure under that
post-training retrofit, not proof that ordered acquisition itself fails.

Next compare fresh stock vs ordered writer **and reader together from the same
pristine native checkpoint**, with matched physical W-credit schedules,
actual native source trajectories, source-order role swaps, held-out source
phrasing, strict current-scope validation and old exact answers. Separate
lawful directed composition rows from single source rows at acquisition;
do not allow a numeric third-row resonance to certify composed knowledge.
Keep native thresholds, full-vocab readout and actual event/EOS outcomes;
no direct W/logit manipulation or hidden teacher target. Compare source-only
SDR vs ordinary training bi-SDR independently and protect unrelated row/IDF
state. Only activate after replicable held-source acquisition, old exact
retention, unsupported controls and state integrity pass. No B/GPU here.

Important limitations: one actual native owner, exploratory finite
literal source/request grammar, no independent source-world acquisition,
candidate writes replayed from observed historical training, not a live
new-owner training stage. Exact current owner snapshot accessed under
authorized prior P89 artifacts; no raw tensor or checkpoint is distributed.
The detached bank is not a native source/provenance authority or a fact grant.

## Reproduction and artifacts
Run `reproduce.sh` with the exact native checkout, public assets root,
authorized P89 core directory, P89 prior verified helper directory
(containing `native89.py`) and a fresh output directory. Original P89
checkpoint and receipt hashes are pinned in `audit100.py`; exact owner
restore verified by native P89 helper. PyTorch CPU dependency paths can be
supplied through PYTHONPATH. Unit tests require native runtime modules.
`audit100.py` reproduces stock exact component receipt and candidate summary;
`controls100.py` provides matched negative-control analysis. The posthoc
summarizer is not imported by the native candidate or generation. Focused
9/9 regression tests pass. Code package contains only sources, count/scalar
summaries, and hashes; full event tensor arrays, raw full-score arrays,
checkpoints and source corpus are excluded.
