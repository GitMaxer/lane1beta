# R9 — независимая проверка G8 на настоящем native3527

**Результат:** причинно восстановлена различимость исходных ref и mass *до CA3, в фактическом физическом read и full-vocabulary scores*. Не доказано приобретение knowledge, корректный ответ или устойчивое обучение.

G8 v2 actual native CPU, тот же seed3527, 32 distinct source rows /16 exact literal one-factor pairs (8 ref-only,8 mass-only), шесть исходных ref-групп. 98 actual read-only observations, включая 2 stock-bare; 392 actual physical eval ticks, 128/arm +8 bare, 196 полных 50 257-word score arrays. All first-eventful, exact pristine owner/W/tick restoration; 2/2 bare/wrapped stock parity (exact native signature). 0 native train ticks, teacher_targets=0. Root wall407.775s. R9 no owner, independently reconstructs BPE bytes from pinned public GPT2 assets; all32 raw sources, both participant refs/mass four literal spans, six exact protected BPE occurrence sites per source. Exact archive and per-row SHA, actual vector/SDR/read/score bytes verified. Full score originals remain in G8 raw archive, compact R9 no duplicate.

First failed launch before any observation preserved separately: initial owner pin before BPE inventory preflight. Actual v2 start confirms owner_before_BPE_preflight141326dc... vs after5481d9d7..., pinned after. Failure was rollback gate, not evidence against typed filtering. All v2 gates retained.

## Source-specific actual delivery, matched cardinality

64 actual per-source matched site/dose receipts (32 primary +32 fallback). Preserve restores all six missing source sites from *both participants* to actual inner stimulus **and** actual inner SDR with exact resulting ID positions; cardinality-sham inserts equal number of actual omitted nonprotected source sites and restores no protected site. Primary 20→26 IDs every source; fallback 18→24 (28 sources) and17→23 (4 sources). Stock fewer IDs, not dose-matched; candidate and sham exactly matched cardinality. All actual inner q64 bytes and SDR bytes match actual first/second CA3 cleanup events. No blind vector angle, no new token from elsewhere, native weighting unchanged. All64 actual cleanup calls per arm return no_match on this pristine owner, hence no CA3 authority/row retention conclusion.

## Causal paired outcome

All16 source changes produce distinct raw_query bytes in **all** arms. For stock and cardinality sham all16 pairs remain exactly identical through actual primary/fallback q AND SDR, preparation and selected q64, full physical event hashes (input/router/Mesh/spikes/weights/winner), first 516D read, first all 50 257 scores and observed output sequence. Same-source stock→sham perturbation changes all32 actual read/score/physical traces, but does not restore any paired source distinction: a strong size-matched specificity control.

Preserve restores distinct primary q, fallback q, both SDRs, selected q, first read, full score and physical trace on **16/16** pairs, vs0/16 stock and0/16 sham. All eventful4 ticks/source, same total physical clock dose. Distances below are unit-normalized vector L2 (read and score dimension different; not measured physical energy):

| Preserve pair kind | N | Primary q median | Fallback/selected q median | Selected max | First read median | Full score median |
|---|---:|---:|---:|---:|---:|---:|
| Literal ref-only | 8 | .04068 | .03626 | .04843 | .03763 | .01213 |
| Literal mass-only | 8 | .03314 | .03406 | .04933 | .03893 | .01242 |

All actual selected q cosine≥.985 (16/16 still intramerge). 4/16 source pairs now differ in first winner and observed two-token sequence (2 ref,2 mass), 12/16 still same. Stock/sham0/16 output-sequence distinction. No right/wrong concept in this read-only diagnostic; changing output is not efficacy. Native downstream distinctions demonstrate source information is physically propagated under this owner, not that it is learned or used correctly.

## Next step: source-qualified typed salience/address, not blind rotation

G8 proves information survival and actual read/score distinction; native ACh short-token .25 still gives small distances vs merge boundary sqrt(2*(1−.985))≈.173205. Existing selected q max<.05. Need independent CAL/held source groups and actual donor/typed gain controls while preserving both participant fields, exact source occurrence positions, and same total added weight. Consider field-local marker→value redistribution or explicitly controlled per-literal-field salience (ref two pieces share total budget, mass one). Compare source preserve .25 vs fixed bounded typed gain and exact additive-weight matched sham in same source; actual native weighted sum/temporal encoder/SDR, same retained cardinality, no target. Role orientation, template/context/query nuisances measured separately, no degradation gate. If CAL cannot obtain adequate separation at bounded gain, abstain and use source-qualified explicit address mechanism; held never retunes. Later native supervised known-source acquisition and new held combinations/EOS, no premature production promotion.

## Exact receipts/replay

audit_g8.py (independent source parser/byte vocabulary mapping, site selection recomputation, actual inner q and SDR delivery matching, native physical/score byte checks); audit_g8_prefix.py (only completed prefix rows, no completion claim); R9_PREREGISTRATION.md, R9_START_PINS.sha256. R9_START_INVENTORY.json + R9_FIRST_LAUNCH_NOTE.md preserve setup failure's literal inventory. r9_g8_native3527/report.json and compact_receipts.jsonl.gz contain actual per-source q bytes, exact filter records, BPE pieces/positions, physical/read/score SHA, pair comparisons and archive origin. R9_RUN.log/R9_VERIFY.log confirms independent second replay from full raw, exact report and compact receipts; R9_RAW_MANIFEST.sha256. Native originals retained by parent. No source/core/main changes by R9.

Reproduce: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 audit_g8.py <native3527.v2.jsonl> --vocab <pinned GPT2 vocab.json> --merges <pinned merges.txt> --out r9_replay; compare original report and compact SHA.
