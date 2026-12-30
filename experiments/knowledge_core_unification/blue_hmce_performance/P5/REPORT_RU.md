# P5 — независимый аудит G4b: router-null условие выполнено, преимущества native expression нет

**Итог:** на реальном текущем R и θ успешно квалифицированы 32/32 router-null source rotations при дозе .35 rad. Условные статические projection scores Rq и Rroll(q,1) сохранены с ошибкой порядка 1e-8, одновременно разведены 8/8 противоположных participant orientations. Однако в штатной обученной физиологии этого seed оба unconstrained global arms также сохранили доступность события и actual routes; все пять режимов остались на immediate EOS без полного правильного ответа. **Не доказаны ни acquisition, ни rescue, ни преимущество adaptive над sham.** Условие математически пригодно для следующего причинного gate, но не гарантирует native routing, тем более обучение.

## Инвентарь и exact owner

Реальный G4b seed3451, свежие Alice/Harry/Emily/David, 4×256 native owner. Одна stock A wave: 32 lessons, 320 физических train ticks, 62 реальных scored positions. Затем пять acute arms, по 8 знакомых train template0 и8 held template2 source, read-only с восстановлением каждого read, 80 actual eval rows, 480 actual physical free ticks (96 каждый arm), завершено COMPLETE, wall475.934с. Это не сравнение пяти отдельно обученных организмов. Ни одного нового физического такта наш audit не запускал.

- Полный raw SHA256 59db06fe14a6da253a92b8725c228eafd809adcd2796bfc8c74e3c0f6966b6d3, 33,653,195 байт, 379 newline records, no trailing partial, 5/5 completed arms, 0 excluded. Полный native сырой файл находится в G4 package (здесь не дублируем).
- Точный trained owner 88676faba2dc6063bdddf5fd55cd386b7a8c86f57a1b5047a6d83c61ed2de365, W c023eed7066f52bb575bac5561612c1013dfcb3037fdaa1ab6f44cba6a86e1e4, native clock320. 80/80 panel owner/W joins и 5/5 terminal arm owner/W/clock restore; финальный COMPLETE owner/W идентичны.
- R SHA fed228f24d7b5600999b2ce128756902941e7510f6a77bfbb041676244eed827, θ SHA 8b5f619fc253369a56c60be5089605b36b40645eb2dcda7e7d64115375a55c38. Live captured R/θ в 32 null calls байтово равны trained state. В global arms R/θ взяты из этого trained-state witness как **условная проекция**; не выдаются за live re-capture на каждом такте.
- Проверено 480 actual physical frames ×7 raw hashed tensors, полные first score arrays 80×50,257 FP32 с SHA/argmax, separate actual decoder read vector, все first receipt windows и contiguous actual ticks. Не было дополнительных recovery windows или continuation positions. Actual source raw digest, exact stock cleanup input/selected pole/row indices/resonances/base q join для всех64 candidate/stock comparisons, без выбора новой CA3 строки.
- Версионированный independent audit не импортирует root rotate или native owner. 6/6 synthetic harness tests (exact/malformed/partial/feasibility), 2/2 static rank tests. Первоначальный actual prefix имел 0 completed arm и был исключен; stock-only и дальнейшие completed prefixes сохранены отдельно. Final no partial rows. Ни внешние target labels, ни expected token не участвуют в проверке геометрической транспортировки; exact/EOS — измеренные native outcome flags.

## 1. Условное математическое свойство действительно реализовано

Проверено отдельно F=[R; roll(R,-1,axis=1)], вычислением Rq и прямого R roll(q,1), independent singular rank8, nullspace56, доля энергии q в nullspace .86550–.97433 (median .90714), то есть нужная геодезическая доза допустима. Все16+16 null variants qualified, 0 abstentions, matched .35 rad. Все4 candidate modes 64/64 norm error <2e-6 и angle error <2e-6. Actual global and null orthogonal sham tangents independently verified: max |cos|2.87e-8 global and4.42e-8 null, 16 pairs each.

| source-only post mode | median combined max coordinate drift | worst observed | actual prefill R*x drift median | returned-angle range |
|---|---:|---:|---:|---:|
| stock |0|0|0|0 (FP64 angle residual≤2.11e-8)|
| global adaptive |.07149|.10665|.06030|.349999996–.350000004|
| global sham |.06956|.11746|.05778|.349999995–.350000004|
| null adaptive |4.66e-9|1.01e-8|4.04e-9|.349999994–.350000005|
| null sham |5.58e-9|7.33e-9|5.14e-9|.349999995–.350000006|

Native null allowed bound ~2.09e-6, actual errors far below. Physical prep really used normalized returned q and roll(q,1): two recorded physical prefill cues per row, max coordinate error versus FP64 normalized construction 3.10e-8 across arms, strict <2e-6. Thus this is not just a detached certificate that never enters the organism — actual physical inputs verify conditional first two projections.

## 2. Но статический projection не равен actual recurrent router

На этой once-trained state все четыре кандидата сохраняют exact stock active route sets на 96/96 aligned frames (32 prefill,64 decoder), 384/384 sum comparison. Global mode меняет статические проекции на несколько сотых и даже условный top2 rank; однако actual route sets одинаковы. Null mode сохраняет статические top2, но фактические веса и вектора router_input все равно отличаются. Никаких восстановления события из-за null, потому что отсутствие события не возникло ни у какой acute arm.

| candidate | conditional static top2 same q/roll (из16/16) | actual prep routes same | actual decoder routes same | median gate L1 prep/decoder |
|---|---:|---:|---:|---:|
| global adaptive |10/16,14/16|32/32|64/64|.00284/.00209|
| global sham |14/16,14/16|32/32|64/64|.00198/.00133|
| null adaptive |16/16,16/16|32/32|64/64|.00164/.00275|
| null sham |16/16,16/16|32/32|64/64|.00104/.00176|

Static top2 of R*x - captured theta is defined only when margin >2e-6 (all cases here). For the actual captured router_input vector, this narrow expression matches actual prep set16/32 per arm and actual decoder set0/64 across **every** mode including stock. Therefore it is not the full runtime routing law; no reconstruction of actual per-tick logits or θ assumed from trained snapshot. Gate uses dynamic history, state and other native terms. Counterfactual static rank differs even when actual top-k does not.

| candidate | actual router_input projection drift (median) prep / decoder | actual decoder physical input projection drift (median) |
|---|---:|---:|
| global adaptive |.00630 / .00501|.02608|
| global sham |.00730 / .00474|.03677|
| null adaptive |.00300 / .00408|.02544|
| null sham |.00243 / .00344|.02676|

Именно это ограничение: null mathematical Rq/Rroll constraint действует при фиксированных R/θ на входах q и roll(q,1), **не** на actual later decoder input/previous-spike transformations. Even live R/theta witnesses only at preparation; per-tick weights/current/chemical state are not all captured here. Cannot infer a causal link from conditional projection differences to spike availability. P4 3389 observed route/recovery assoc only; G4b fresh seed acute had no route-loss condition to test rescue.

## 3. Реальные спайки и expression

| arm | prep actual spikes | first decoder actual spikes | first eventful | immediate EOS | exact content+EOS | physical ticks |
|---|---:|---:|---:|---:|---:|---:|
| stock |960|1624|16/16|16/16|0/16|96|
| global adaptive |979|1641|16/16|16/16|0/16|96|
| global sham |957|1632|16/16|16/16|0/16|96|
| null adaptive |975|1637|16/16|16/16|0/16|96|
| null sham |968|1640|16/16|16/16|0/16|96|

All prep firing only zone3; decoder zone1 totals1140 in every arm and zone2 totals484/501/492/497/500. Native learned_eos flag16/16 each corresponds to immediate EOS, **not** learned correct content followed by EOS. No continuation positions available. All64 comparisons actual read vector SHA and full score SHA changed vs same stock source, while emitted token outcome unchanged. Median full score difference L2 global adaptive/sham 2.922/2.743, null adaptive/sham2.826/2.948; median read cosine .98508/.98673/.98449/.98439. Smaller/larger numeric output drift is not proof of improved knowledge.

## 4. Разведение ролей в выражении, но не CA3 admission

Восемь противоположных participant orientation pairs by literal source parser (four familiar/four held), same unordered participants/question/context/template. No output target used to select pairs. Raw query cosine median .99905, actual first cleanup raw median .99892; actual selected stock base median 1.0, all 0/8 below .985 in every arm. Exact same stock base and CA3 index arithmetic after source-oriented post transport. Returned q and actual first physical input: stock 0/8, all4 candidates 8/8 below .985; median .96416 global adaptive, .96202 global sham, .96596 null adaptive, .96523 null sham. Both members eventful8/8 across all arms. The threshold is descriptive for geometry; this post-selected transport deliberately leaves CA3 memory merging unchanged, so do not claim collision fix at storage level. No superiority over matched angle/sham. Geometry separation is real through native prep, but not learned role correctness or free expression.

## 5. Decision

Mathematical/physical ingress qualification successful. Do not promote as an acquisition or physiologic fix based on G4b; no actual acute failure to rescue. If follow-up engineering is justified, use a real previously failing trained regime, matched same-owner acute stock/global/null/sham at equal budgets, then independent training A→B/B→A only if event/rescue gate is causally informative. Pair actual router+afferents+current/chemistry observers and role separation; compare against optional independent P4 one-zone recovery overlap test (not executed), distinguish address geometry from physical drive. No new GPU runtime, energy, or physical training action was made in this audit. No surfaced authorized Colab execution connector, therefore real free GPU availability not verified; no credential probing or paid runtime.

## Reproduction

Use full exact raw G4b JSONL (reconstruct from raw package parts in original order if archived; verify SHA before audit). From P5: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 audit_acute.py RAW.jsonl --out result.json.gz; python3 static_route.py result.json.gz --out static_rank.json. Synthetic python3 -m unittest -v test_audit_acute.py test_static_route.py. Pinned native and P4 helper files fail closed on SHA mismatch. Prefix parser v0 retained for original prefix snapshots, later strengthened actual prefill/base gates and separated immediate EOS from native flag; no geometry changed. Final gzip contains per-source audit features, original tensor hashes, exact query vectors and derived measures, not giant full raw score arrays. summary.json excludes rows but includes all paired per-phase summaries; static_rank.json records conditional static rank comparisons. Full raw remains in root G4 package, not duplicated. SHA256SUMS_FINAL covers final package, separate prefix manifests preserve early incomplete data provenance.
