# G13f — actual native read-only literal query-marker motor intervention, seed3667

**Terminal:** `COMPLETE_READ_ONLY_MARKER_DIAGNOSTIC`. Независимый замороженный аудитор PASS, exact raw SHA `42c0d40699c9cb2e24858e74400843e2fd1c6c9bd6fb3e56f8e39e8b6cf78d2f`, 127 rows / 71,951,946 bytes. Полный cohort 96 actual panels (4 arms ×24, 12 paired first/last sources), 192 actual full 50,257 FP32 score arrays, 192/192 event available. 10,215 typed tensor hash checks, all actual score/read/receipt/clock joins. 480 evaluation physical ticks (120 each), +24 source-only physical sensory prep ticks (12×2), exact owner/tick/W/ledger restoration. 12 actual typed source-only CA3 row writes, no language teaching, no target IDs, no W training, no acquisition or correctness evaluation. Stock здесь означает stock **motor** под общей source-qualified G13c route, не bare unrelated stock system. Independent full frozen prelaunch manifest14/14 verified.

## Причинная локализация первого/последнего запроса

В этой паре источник сохраняет оба события, их порядок и точные CA3 rows/poles; меняется literal query marker first/last. Native concept list отличается у каждой из 12 пар во всех arms, но stock всё равно даёт одинаковую физическую preparation и identical scores. Модуль использует actual literal native `get_vec64` codebook, только меняет последнюю (третью) native motor preparation, не правит два event poles, не модифицирует native decoder sum и не получает target. Same-source matched comparison каждого treatment vs stock: actual concepts, first two full captured physical frames, source identities/selected rows/poles, decoder sum и total clocks сохраняются; third forward меняется, в контролях и treatment norm preserved и angle=.15 rad. Native motor independently reconstructed byte-exact from actual selected endpoint; actual forwarded and cap inputs joined byte-by-byte.

| Actual first/last pair metric (out of12) | Stock motor | Literal marker | Common direction | Orthogonal direction |
|--|--:|--:|--:|--:|
| Same actual source rows/poles and native decoder sum |12|12|12|12|
| Same first2 captured physical frames |12|12|12|12|
| Same original native motor |12|12|12|12|
| Same delivered third motor |12|0|12|12|
| Same third spike/mesh bytes |12|0|12|12|
| Both actual first events available |12|12|12|12|
| Same committed first read |12|0|12|12|
| Same first full-vocabulary score |12|0|12|12|
| Same first argmax/actual full decision sequence |12|11|12|12|

Marker within-pair changed delivered motor norm-matched L2 median .22489176 (range .22371819–.22550858); pair angle median .22536840 rad (range .22418738–.22598916). Read L2 median .05706609 (range .05270584–.06887211); full 50,257 score L2 median .45661195 (range .39614424–.54737821). Other three arms all exact within-pair L2=0. Second-position read and full score also changed in **11/11 source pairs with exactly matched actual first-token prefix**; the remaining pair takes a different first token, so continuation is not matched. All 96 actual free generations have two eventful decisions and none immediate/learned EOS; no label assigned as correct. The one marker pair with changed output is literal first→“Stan Hey” vs last→“Press Out”, actual arbitrary native decisions, not evidence that organism learned query semantics.

Same-source vs stock perturbation (24 each): median read L2 marker .04271013, common .04025184, orthogonal .04498729; full-score L2 .31320484/.33196867/.34621897. Actual full decision sequence changed 1/24 marker, 0/24 common, 2/24 orthogonal; first event spike count stayed equal 19/24,20/24,20/24 respectively; first zonal tick availability and total physical ticks stayed equal24/24 each. This explicitly rejects interpreting any score change as specific semantic advantage. The claim is narrower and valuable: **supplying source query-marker information through the third existing native physical preparation step actually changes spiking/mesh representation and native read/score even though the usual selected event geometry and unordered decoder sum do not distinguish these markers.**

Causal limit: common/orthogonal controls match each motor’s angle/norm to the original, but both use the same direction within a first/last pair with identical original motor and thus **do not match pairwise angular separation**. Literal direction’s semantic superiority, cross-source consistency, target acquisition, and old-instance retention are untested. A future prospective control must retain each original motor, angle/norm and pair separation while permuting actual source-marker association and/or using a target-free nonsemantic pair of tangent directions. No new owner is launched here.

## Exact reproducibility

Four arms all terminal exact common owner/W/ledger, no target. The frozen audit is `audit_g13f_marker_native.py` SHA8917fc4cf5ab5b05124894f27cac273ad8bda60e697619261356d9854bdadc35, actual results in `G13F_3667_INDEPENDENT_AUDIT.json`. Additional read-only posthoc physical/prefix/argmax decomposition `analyze_g13f_pair_mechanism.py` uses exact raw SHA of full frozen audit; no score fitting or new execution. `results/G13F_3667_RAW.index.json` records five gzip slices and each SHA; concatenated compressed SHA `978f3290ecf8c03a3085fa5723f2a5a49453dd9a1414cb298ae5ec735f961e0c`. Independent actual readback recombined every persisted part and decompressed to original SHA/bytes/lines. Original raw kept untouched. For reproduction:

```bash
cat results/G13F_3667_RAW.jsonl.gz.part* | gzip -d > /tmp/3667.jsonl
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python audit_g13f_marker_native.py /tmp/3667.jsonl --vocab /path/pinned/gpt2/vocab.json --out /tmp/3667.audit.json
python analyze_g13f_pair_mechanism.py /tmp/3667.jsonl --audit /tmp/3667.audit.json --out /tmp/3667.pairs.json
sha256sum -c G13F_3667_RESULT_MANIFEST.sha256
```
