# HMCE2 Wave 3 — Contextual Dendritic Binding and Native Acquisition

Research branch `multidemensionalHMCE2` only. Parent Wave 2
`c22fe536ce90b7413d3b54aa8e52997b4d1b6777`. Exact parent runtime
package SHA-256 `87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71`
(233 Python files); Wave 3 runtime package
`505a685b5fcaaca8c9c5fd0e28fec3bd0b8103ef02219895612a7bcc187ffe48`
(234 Python files). No checkpoint, no changes to any other branch,
no default activation or release/assimilation claim.

## 1. Direct specialization of seven real branches

The native `DendriticTree` already contains seven physical nonlinear
branch channels, with shared masked afferent weights, one lower-
triangular cascade, local Ca/NMDA plateaus, BAC and apical modulation,
soma integration and local FEP/STDP. These are not seven abstract
logical labels or seven serial nonlinear layers. The experiment binds
different evidence to the native branch indices, rather than rotating
a shared 64-D CA3 input as in Wave 2.

| Physical branch | Experimental evidence |
|---|---|
| D1 | Textual sensory modality: admitted lexical proposal or a qualified textual carrier of another admitted input proposal (0.5; presence only, not inferred semantic category). |
| D2 | Independent native BPE/VSA sensory classification, signed admitted proposal. |
| D3 | Independently calibrated grammatical-role direction (agent vs negative). |
| D4 | Source-trained bounded participant envelopes, observed ordered participant VSA separation, and exact UTF-8/BPE span intersections. |
| D5 | Exact registered raw input, packet and model revision pins, only if some other proposal is admitted. Provenance availability, **not** verified factual truth or reliability. |
| D6 | Signed calibrated warning/no-warning salience; no synthetic neuromodulator state. |
| D7 | Context continuity gated by the previous actual nonzero afferent observation of the same tree and occurrence. Ephemeral short-term trace, **not** acquired episodic or long-term retention. |

`ziwago/core/dendritic_binding.py` introduces a bounded, explicit,
owner-local context (ContextVar) containing the seven-channel signed
proposal and known mask. The only modified native calculation is the
local Ca threshold in `ziwago/core/dendrite.py` after existing
chemistry / BAC / apical gates and before native ignition and branch
nonlinearity. For a participating afferent row,

```
theta'[b,n,k] = theta_native[b,n,k] - 6 mV * admitted_score[b,k]
```

D7 is scaled by the bounded previous actual afferent amplitude; no
previous event of this occurrence => no D7 shift. An entirely zero
afferent row cannot be shifted. The typed arm maintains physical
specialization, sham applies a fixed derangement to the signed profile,
opposite negates it, stock/no-grant returns the exact original path.
Equal requested absolute shift budgets for a given evidence/trace and
physical afferent row, not a proof of matched metabolic or realized
synaptic budgets across divergent organisms. This modifies no output
logits, target-token IDs, thresholds outside the branch context,
clocks, weight ownership, chemistry values, or physical events by fiat.
The local native FEP/credit still receives the actual resulting
branch drive. No context field is serialized into the owner.
Nested contexts restore on exit/exception. Low-level profile pins are
experimental provenance identifiers, not an authenticated security
boundary or authority to act.

`evidence.py` binds source raw bytes, exact BPE events, occurrence,
packet SHA, and current classifier/role-atlas pin. A source
substitution or unknown/unregistered input withholds the profile.
Simple explicit nonassertive markers withhold; this is a bounded
fixture scope rule, not general negation or natural-language parsing.
`role_binding.py` acquires two role envelope forms (pass-to and
left-for; separate requester direction) from disjoint fit/cal groups.
The actual native examples use distinct participants and objects;
the direction is from the independently annotated input grammar,
not a target or answer token. New participants, UTF-8 byte exactness,
role swaps and unregistered forms are checked. Pattern families are
shared and the participant envelope is bounded and not a parser for
arbitrary syntax or ambiguity. Disagreement between learned role
direction and structural direction withholds both role channels.
This version does not claim atlas-authorized identity/factual content;
Wave 2's read-only UKC/HMCE bridge remains separate.

## 2. Physical causal qualification and fallback

`branch_audit.py` loads the exact parent native DendriticTree source
(SHA-256 `2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523`)
and current implementation. 3 successive forward/local learning
steps per seed (8311, 8317) are bit-identical with no context:
outputs and all compared tensor states/weights, 6/6. Nine direct
contracts passed and three real pinned BPE evidence contracts passed.

On controlled actual dendritic inputs, each named typed branch is
isolated one-at-a-time, with stock/sham/opposite starting at the same
state. All 14/14 branch/seed combinations change the selected
physical drive, and both D7 arms withhold the first physical step.
Actual somatic integrated currents change too:

| Branch | Seed 8311 local drive delta | Seed 8317 local drive delta |
|---|---:|---:|
| D1 | 0.031643 | 0.028609 |
| D2 | 0.023374 | 0.026137 |
| D3 | 0.025523 | 0.026831 |
| D4 | 0.020411 | 0.027734 |
| D5 | 0.027685 | 0.023853 |
| D6 | 0.031120 | 0.026663 |
| D7 | 0.030595 | 0.022547 |

Raw actual on/voltage/drive/shift/soma observations in
`branch_audit_results.json.gz`; compact results in
`branch_audit_summary.json`. These are causal tests on the real
native isolated physical component, not evidence of full SNN
acquisition or semantic generalization.

## 3. Localize Wave 2 eventless training (stock)

First, run the exact **unmodified** Wave 2 native runtime and cases,
same two seed, full 50,257 vocab, same one native wave per phase,
but set the native `language_full_window=True` and 4-ms token
dwell rather than adaptive early stopping. The original owner
and trainer remain in use. This was done before modifying the
runtime to preserve the Wave 2 pin.

| Stock protocol (2 seeds × A/B) | Training ticks | Actual spiking updates / target opportunities | Eventless | Correct content + EOS after B |
|---|---:|---:|---:|---:|
| Wave 2 adaptive | 32 | 4/16 | 12 | 0/16 |
| Wave 3 fixed dwell, parent runtime | 80 | 16/16 | 0 | 0/16 |

On both fixed-dwell seeds all 8 post-B generations immediately
selected learned EOS, so the acquisition bottleneck is **not just**
eventless physiology. More physical time enables plasticity, but
does not ensure discriminative content/EOS features. Native readout
collapse remains observable. Raw and summary in
`stock_fixed_cpu.jsonl.gz` and `stock_fixed_summary.json`.
This is a fixed-dwell localization, not a resource-matched result.

## 4. Native acquisition protocol

The initial attempted content-first curriculum on a single-BPE
answer was rejected by the native trainer: *An intermediate
response window must contain at least two BPEs*. This is a genuine
native integrity gate; no bypass. See `initial_admission_failure.log`.
That incomplete attempt is not included in the results.

The revised protocol uses three-BPE final answers (with a declared
2-BPE actual response-prefix intermediate window) on the same
eight input prompts, trained first A then B. The native trainer
gets one open-window prefix exposure and then one complete
final-answer exposure including the native EOS. All arms use
fixed 4-ms dwell, the actual original train function with spiking
module, full 50,257 BPE candidates, same fixed initial owner
snapshot per seed. Two train and two held prompts per family.
Classifier annotations and role grammar examples are disjoint
from the actual answers and prompts, with shared lexical families.
Free generation uses original raw greedy argmax with max 5 tokens,
one bounded recovery window, actual event receipts, restore after
each case, no teacher-prefix at evaluation. Exact no-grant test
uses an *admitted* source, not a previously unknown prompt.
Raw training records include native readout delta, Mesh update
norm, eventless, update and physical tick counts; not full matched
ATP or neuromodulator exposure. Requested gain/shift budgets are
matched by sham/opposite for a given profile/trace; measured
physical and synaptic deltas can diverge, and are reported.
The final answers share the BPE token `is`; this is an explicitly
noted test-design confound, not evidence of general failure at all
response distributions. A second disjoint-token panel is supplied
by `balanced_acquisition.py`.

## 5. Reproduction

Run exact branch checkout with project dependencies (Python >=3.11,
CPU torch appropriate to system; here Python 3.12.16, NumPy 2.3.5,
torch 2.16.0+cpu). No imported user checkpoint. The pinned public
GPT-2 `data/gpt2/vocab.json` and `merges.txt` assets are not committed;
their SHA-256 checks remain in the native runner. The native source
pin deliberately rejects other versions. Run one heavy job at a
time, with bounded elapsed time and single CPU thread. Native
fixed-dwell experiment on Wave 2 uses the old pin: create a
detached checkout of the parent and copy only `stock_acquisition.py`
into its matching experiment directory before executing it.

```bash
H=experiments/knowledge_core_unification/hmce
W=$H/wave3
export PYTHONPATH="$PWD:$PWD/$H:$PWD/$H/wave2"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$W/test_binding.py"
python "$W/test_evidence.py"
git show c22fe536ce90b7413d3b54aa8e52997b4d1b6777:ziwago/core/dendrite.py > /tmp/parent-dendrite.py
python "$W/branch_audit.py" /tmp/parent-dendrite.py > /tmp/branch-audit.json
python "$W/native_dendritic.py" --device cpu --seeds 8311 8317 --max-seconds 480 --out /tmp/hmce3-native.jsonl
python "$W/native_audit.py" /tmp/hmce3-native.jsonl
python "$W/balanced_acquisition.py" --seeds 8311 8317 --modes stock typed --out /tmp/hmce3-balanced.jsonl
```

Source-bound receipts, actual free outputs, program logs and SHA
manifest are retained. The modified runtime is only enabled inside
experiment contexts; there is no production profile registration
or default behavior change. Release and assimilation remain false.

## 6. Completed four-arm native CPU results

Both seeds completed all four arms, seed 8311 in 159.54 s, seed
8317 in 151.84 s. 68 complete raw JSONL observation records
(929,898 bytes; SHA-256
`66255972e611ad01465e32e336844950b2518cc729a95342ae7bdd7e5c6378d6`).
Lossless per-seed gzip shards and compact publication summary are
`native_cpu_seed8311.jsonl.gz`, `native_cpu_seed8317.jsonl.gz`,
`native_cpu_summary.json`. `pack_native.py` reproduces them from
the uncompressed run, verifies exact reconstruction; `native_audit.py`
reads any complete raw shard or full log.

| Arm | Physical training ticks (both seeds) | Native spiking updates /48 | Eventless | Correct post-B free content /16 | Correct content + EOS /16 |
|---|---:|---:|---:|---:|---:|
| Stock | 224 | 48 | 0 | 0 | 0 |
| Typed | 224 | 45 | 3 | 0 | 0 |
| Sham | 224 | 45 | 3 | 0 | 0 |
| Opposite | 224 | 46 | 2 | 0 | 0 |

896 matched training ticks, 184/192 spiking updates. On seed 8311
all four arms performed 24/24; on seed 8317, stock 24, typed/sham
21 and opposite 22. Actual readout delta norm sums per seed/arm
and native synaptic Mesh update sums are in the summary; e.g.
seed 8317 stock 8.628970 readout, typed 7.459579; not equal realized
synaptic budgets. Any causal interpretation must retain that
difference. Native runtime gate local step does not guarantee
eventful zonal/mesh output. Evaluation durations vary (post-B per
arm 176–204 ticks). Eight of eight owner rollbacks exact, and
eight of eight stock/no-grant comparisons on **active** source
profiles were identical (full observed free rows, native physical
branch aggregation, same owner SHA). The no-grant test does not
rely on an unknown classifier output.

In full Flat the typed arms actually shifted every physical branch.
Counts are branch-owner calls, not unique token/tick counts:

| Channel | Nonzero native shift calls across two typed arms |
|---|---:|
| D1 | 1128 |
| D2 | 728 |
| D3 | 176 |
| D4 | 576 |
| D5 | 1128 |
| D6 | 552 |
| D7 | 1068 |

The role-envelope D4 admitted both native B training inputs for
which Wave 2's lexical classifier abstained. D3 remained withheld
on those role-training inputs; both held B questions received
D3 signed proposals. D1 lexical chart remained abstinent in this
panel, so its physical carrier used the exact-source modality
fallback (not a learned semantic label). Do not count D1 as a
new lexical semantic accuracy result.

All 64 post-B free rollouts across two seeds and four arms produced
the same string `is is is is is` (token budget stopped the sequence).
No exact learned content or complete answer with EOS; no successful
A acquisition to assess retention. Physical specialization is
causally effective at the native dendrites, yet the effect does
not establish differentiated native language behavior. The shift
controls and fixed dwell enabled a real negative finding, not a
successful cognitive-readout upgrade. The native output shared
token may be a major confound; the independent balanced panel
tests it separately.

**Status:** D1–D7 mechanism and physical qualification implemented;
native causal acquisition gate failed. No activation by default.
