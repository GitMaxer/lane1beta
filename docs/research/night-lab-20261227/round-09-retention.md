# Round 09 — initial recall must not intervene in measured retention

Base `6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f`. CPU PyTorch 2.6.0 one thread. **Rank E5 I3 C2 R1 = 12**. Actual physical trajectory contamination in an existing protected evaluation diagnostic, not a proof of score inflation or a novel learning mechanism.

## Defect and candidate

`evaluation.gates._measure_retention` presents an unpredictable source fact, asks for immediate recall, then presents unrelated filler and asks again. Both baseline query and generated answer occurred in the very trajectory whose delayed retention is measured. Even without learning, those extra native ticks and reafference can refresh or disrupt the state; thus comparing against immediate recall is no longer an independent measurement. The score was not necessarily inflated: the extra intervention could also degrade it.

Reproduced with real native `pure_neural_generate_response` and the existing small Coincidence fixture; a wrapper only observed clocks and complete runtime SHA before/after each call. No result or event was stubbed. Synthetic fact nonces fixed for repeatability; the fixture is not competent on those facts.

| Actual CPU fixture | Source ends | Initial recall ends | Baseline filler starts | Candidate filler starts |
|---|---:|---:|---:|---:|
| Eventful | 50 | 91 | 91 | 50 |
| Silent | 4 | 10 | 10 | 4 |
| Silent + real native synthetic-byte BPE worker | 4 | 10 | 10 | 4 |

Wrap only the initial recall in a nested existing `evaluation_context`; retain independent before-result evidence, then restore exact source state before filler. Also count filler tokens within that reversible context, since native BPE counting may materialize serialized cache pieces even without a physical tick. Initial fact stays on the outer measured trajectory. Source and filler are still presented natively, same target/chunk count, scoring/availability/threshold unchanged. One additional full nested evaluation transaction per retention measurement, no extra physical ticks and no default live runtime change. Full G3 backup/snapshot cost is unmeasured; do not bypass the existing integrity contract to save it.

## Receipts

- Focused cases: **3 baseline fails +1 exceptional rollback control pass → candidate 4/4 pass**. Eventful, silent, native BPE preparation state, exception after real initial query. All retain exact outer full runtime SHA and candidate starts filler at the full post-source native SHA. BPE test uses the real tokenizer implementation with a unique synthetic byte vocabulary (not GPT-2 assets).
- Targeted retention, recency, context recovery, acceptance, generation and existing strict evidence suites: **69 passed**, 0 failures (32.79s).
- Same-owner baseline A/B exact-source function implementation versus candidate: all **3/3 initial source raw reports and complete pre/post SHA equal** (wall latency separately); all **3/3 initial recall reports equal**, same actual ticks, with SHA differing while nested. In an independent complete silent-state tree comparison, the only before/after difference inside the nested pretest was `core._evaluation_depth: 1→2`; no hidden tensor difference. Candidate filler starts at exact source state (not pretest final state), outer anchor restored exactly in all six trials. Silent final scores and reports equal; eventful post-filler output may differ because the intended physical exposure was corrected. No tolerance, no projection of raw state; differences are recorded explicitly. Evidence JSON includes complete raw report hashes (excluding only wall latency), physical clocks, state hashes, outputs, token IDs, BPE cache counts/digests, scoring details. The accompanying reproduction script emits the full synthetic raw reports.
- Read-only independent RecencyBank oracle: 6,144 sequences of five binary inputs, width2, both age-band layouts (1,2,4)/(2,3,5), starts 0,100 and INT64_MAX−5, **30,720/30,720** outputs exact including snapshot/restore; no new RecencyBank defect in this bounded grid. No production modification there.

## Limits

All three retention score pairs were 0 (untrained synthetic fixture), so this is not positive retention or language generation evidence. Counting tokenized filler is not scientific proof of one physical recurrent step per filler token; native cue preparation can compress text. Report currently measures tokenized distractor length, not validated per-token physical exposure. Also the historic UnifiedCurriculumGates uses a shared outer context for separate holdout queries; independent-case isolation is a separate future audit, not changed here. No trainer, official slot protocol, GPU, G3, physical dynamics or main edits.

Tests: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_09_retention_isolation.py`. Full synthetic evidence: from candidate repository root run `python docs/research/night-lab-20261227/round-09-retention-repro.py /path/to/exact/base/ziwago/evaluation/gates.py`. Full raw report aggregate digest includes wall latency values and will differ on new runs; each deterministic raw report hash excludes wall latency. The existing nested evaluation depth difference is reported, not silently removed from state hashes.
