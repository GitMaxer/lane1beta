# M21–M22 — разделяем обнаружение, калибровку и локальное изменение знания
Base Wave16 6358798, M20 743442f.

## M21: двухпороговый discovery и независимый тест смещения
M20 терял высокошумные случаи. Предварительно выбраны relaxed complete-link .80, strict match .93, margin .10, corrected mean bias .12. Вычитаем оценку variance среднего CAL из квадрата ошибки; это не доверительный интервал. 36 fresh panels (seed21101/21109/21121, 256/512D, noise .12/.30, cross-axis cosine 0/.88/.97), 168 held и31 OOD у каждой; все режимы видят одинаковые данные. Flat per-alias means используют тот же admission, отдельно показаны в JSON.

| noise / cosine | M20 correct/wrong/refusal | coarse + CAL correct/wrong/refusal | OOD false coarse+CAL |
|---|---:|---:|---:|
| .12 / 0 |1008/0/0|1008/0/0|0/186|
| .12 / .88 |1008/0/0|336/0/672|6/186|
| .12 / .97 |924/84/0|427/3/578|6/186|
| .30 / 0 |2/35/971|695/298/15|0/186|
| .30 / .88 |2/35/971|477/257/274|0/186|
| .30 / .97 |2/35/971|273/130/605|6/186|

Coarse alone has 562 wrong at .12/.88 and 615 wrong at .30/.97; CAL blocks much of error but loses coverage; close axes also silently accept ambiguous phrase in 6 panels per hard regime. **Not qualified for general default.** Next test replicate residual spectral concentration and joint low-rank basis, not tuning on held answers.

## M22: geometry owner separated from lexical evidence
Separate raw pre/post Pair (no phrase/key/class) and independent Observation (actual GPT2 BPE phrase, raw pre/post). First acquire 4 axes raw, qualify their geometry using independent CAL, later append 2 uncovered directions; attach alias only via disjoint additional FIT/CAL groups. No axis update on alias correction, one immutable COW owner digest, conservative revocation of any axis-admission receipt removes that axis and dependent aliases, unrelated axes stay byte-exact. Source group reuse rejected cross-phase; stale digest refused. Research owner, **not** replacement of shared ExperienceCore. Close-axis novelty >.75 conservatively refused; no general correlated geometry yet. External simulator supplies independent group names, not real-world source authentication. No raw target class passed to acquisition.

12 fresh panels (22111/22123/22129×256/512×noise .03/.12):
- 4→6 axes each panel, 96/96 new keys were refused before binding; **288/288** correct after (error ≤.15).
- **192/192** old alias predictions including exact source pins on expansion; **276/276** unaffected predictions bit-exact after correction of same cue (corrected max norm error .04474).
- 48/48 aliases dependent on revoked geometry source refuse; **240/240** unrelated predictions exact. Unknown 0/72 accepted; 12/12 stale generation rejected.
- 284 source observations/panel, 28 epochs. Not a memory/RAM speed benchmark. M22 still uses exact lexical spans/BPE key, no 64D cue router and no natural-language generalization.
Tests: M20 3/3, M22 3/3. Reproduce `benchmark_intervention_calibration` and `benchmark_revision_intervention` modules with `--assets <root> --out <json>`. Results M21_CALIBRATION_RESULTS.json/M22_REVISION_RESULTS.json.
