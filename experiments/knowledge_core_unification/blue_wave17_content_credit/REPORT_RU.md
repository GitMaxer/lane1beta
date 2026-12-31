# Wave18B — причинная локализация native ONSET vs STOP credit

Exact previously qualified `fullwindow_bank` profile with two arms stock/source-bound, exposed native seed11213 (not independent efficacy). Observer wraps actual native `SLL.learn` and `_language_token_distribution` without altering inputs/weights. All 50257 registered scores inspected, full score arrays SHA256, exact selected four W columns (3 teacher content token IDs plus EOS), actual decoder read, tick sequence, phase flags, observed update receipts. Actual outputs/observed receipt SHA and native W path summaries **18/18 post per arm** exactly equal earlier uninstrumented run; pristine owner pin equal. Final owner whole hashes can differ (runtime records etc), not claim whole final snapshot parity. 1440 actual new ticks (720/arm), exact rollback. Original source inference remains independent; free observer never passes answer to model.

## Localized failure

| actual read metric | stock | source-bound |
|---|---:|---:|
| actual teacher ONSET eventful /36 |35|34|
| actual teacher STOP eventful /36 |35|34|
| last wave teacher ONSET median margin content−EOS *before* native update |−3.4217|−3.6808|
| same teacher last wave ONSET read × real final W median content−EOS |−1.2008|−1.6202|
| teacher STOP median EOS−best known content, final W |+6.0722|+6.2310|
| free first-token median target full-vocab rank before training |13070.5|11377|
| free first-token median target rank after native learning |3|2|
| free first-token post median content−EOS |−1.2220|−1.6817|
| actual content+natural EOS /18 |0|0|

**Key finding:** correct content token has genuinely been promoted from thousands to rank2–4 by native learning; failure is not simply absence of learning or inaccessible CA3. On actual last-wave teacher ONSET reads with same final W, correct content loses to EOS in12/12 for both arms. STOP hugely dominant. All 36 eventful free first decisions immediate EOS. Teacher/final component closure maximum1.05e−5 FP32. Typed source carrier does not solve native credit imbalance; bound content rank2 in12/18 vs stock6/18, but no actual emitted correct content. Purely removing EOS would still not solve all content competition.

## Detached phase-specific correction, strict CAL refusal

Use actual teacher read groups only: one of two taught source stimuli per content class FIT, other CAL, last wave (3 FIT/3 CAL groups, two native observations per group). Source hash split frozen; do not use free answer or read for fit. Project correction into nullspace of observed FIT STOP reads; minimize positive teacher onset EOS deficit under norm cap .25×||real W_EOS||. Subtract correction from **only EOS column**, no native installation. Same-norm STOP-null sham, naive onset mean, stock. FIT STOP rank6, onset residual norms1.23–1.41 vs read norm≈2, i.e. nonzero geometric room. However *independent CAL-source STOP margin* changes0.2882 stock/0.2310 bound exceeds predeclared absolute .05 guard. CAL ONSET positive5/6 stock,4/6 bound, but **both candidates refused**. No live write. Sham CAL positive0/6. Naive ONSET mean hurts STOP much more (2.55–2.61).

Detached free *first-winner certificate* uses only actual prior full-vocab rank: if EOS was winner and correct content was unique rank2, and correction lowers EOS below it (all other columns fixed), correct first decision follows mathematically. In this exposed archive upper bound6 stock/12 bound; candidate6/18 and10/18, sham0/18, naive6/18 and12/18. These are mathematical conditional winner certificates **not native new free-generation run, not continuation/EOS**, and candidates fail CAL. No raw all-vocabulary score reconstruction from hash; full score ranks and hashes exact captured, actual four W-column/read evidence recorded. No held selection.

Next hypothesis Wave18C: isolate native actual phase at **symmetric read/credit projection** (complementary 258D subspaces, same total 516×vocab W, all tokens remain candidates); separate from this rejected EOS-column manipulation. Phase is existing cortical_out.language_onset, not target-conditioned label. Same-budget static half and source-keyed phase-independent sham required, actual W dose and held free content+EOS in two seeds; ordinary source stock/bound kept separate. No runtime promotion.

## Receipts

`native11213.raw.json.xz.part00` and ordered `credit11213.raw.jsonl.xz.part00`…`part26`, `RAW_MANIFEST.json` with raw+compressed hashes and exact per-part SHA. Join in order then decompress; native report 400239 native receipt bytes, trace18397353 bytes, both byte-verified. `audit11213_summary.json`, `phaseprobe11213.json`. Observer only retains actual four weight columns and full-vocab score bytes hash/ranks, not raw full vocabulary matrices. Reproduction:
```bash
python -m experiments.knowledge_core_unification.blue_wave17_content_credit.audit --profile fullwindow_bank --seed 11213 --arms stock bound --assets <assets> --out /tmp/blue17_credit11213.json --audit /tmp/blue17_credit11213.jsonl
python -m experiments.knowledge_core_unification.blue_wave17_content_credit.analyze --native /tmp/blue17_credit11213.json --trace /tmp/blue17_credit11213.jsonl --out /tmp/audit_summary.json
python -m experiments.knowledge_core_unification.blue_wave17_content_credit.phase_probe --native /tmp/blue17_credit11213.json --trace /tmp/blue17_credit11213.jsonl --out /tmp/phaseprobe.json
```
