# G10b — реальное нативное обучение апикального onset и узкое место транспорта в Mesh

**Итог: источник и сам SWR writer квалифицированы, свободное выражение провалено.** Seed3567, один реальный CPU owner с 4×256, pinned UKC/Blue, 96 нативных source-keyed уроков (960 физических тактов), 8 уникальных фактических CA3 строк и зарегистрированных live traces [content,EOS]. Независимое подтверждение нового seed относительно изолированного G10a. 80 настоящих free-generation reads, 736 физических eval тактов, 104 точных полновокабулярных score массива по 50,257 токенов. Все 80 onset→native sparse apical code→native gate12→score-context доведены и проверены. У всех 5 arms полный точный owner/W/clock/sidecar restoration, финальное возвращение в один общий приобретённый owner. Wall 625.976 s. Не полноценный sleep, не предлагаем внешние logits и не меняли main.

## Реальный writer и внутренняя причинность

Нативный `imprint_apical_replay` через **actual live уникальный trace[0]** каждой конкретной строки, не через внешний label в cue. 96 одинаковых фактических replay exposure для каждого из трёх arms, точная Frobenius-доза .01 на фактическую SWR матрицу; 288 реальных записей; дозы .959999996/.960000001/.959999993 соответственно duplicate/typed/rotated, независимый пересчёт каждого точного sparse before/after и контроль остальных native W каналов. Native duplicate использует реальный row vector, typed стабильный source-only cue, rotated равный угол/норма и детерминированная глобальная перестановка координат. Один и тот же cue и sparse code повторно реально прочитаны в onset на исходной и новой форме того же фактического source-key; pos>0 не менялся. Неизвестные сочетания новых отношений не проверены (held новая форма знакомой source-key, не новое знание).

| Arm | Strict correct actual apical scores /16 (9 active native columns) | Actual free content+EOS /16 | Immediate EOS /16 | Homonym pair same code /8 |
|---|---:|---:|---:|---:|
| no replay/native cue | 0 (flat zero) | 6 | 4 | 8 |
| no replay/typed cue | 0 (flat zero) | 6 | 4 | 0 |
| native duplicate replay | 8 | 0 | 16 | 8 |
| typed replay | **16** | **0** | **16** | **0** |
| rotated replay | **16** | **0** | **16** | **0** |

У typed без replay all16 physical/read/full score different vs no-replay native, но тот же первый выбранный токен и та же точность. У typed/rotated replay all8 homonym pairs различные physical first read, full scores и score-context, хотя решения одинаково EOS. Native duplicate сохраняет полную коллизию восьми пар. Типизированная геометрия **не превосходит rotated sham**: разделение стабильных source-coded onset действительно позволяет writer усвоить правильный row-specific score, но специфический семантический chart не доказал добавочную ценность. Это не отсутствие обучения SWR и не отсутствие физической передачи; это не преобразование выученного промежуточного score в правильный full-vocab output.

## Локализация transport bottleneck (дополнительный независимый анализ)

| Arm | Median actual apical target gap | Score span | Entropy confidence | Norm score-context | Median actual full-vocab target gap |
|---|---:|---:|---:|---:|---:|
| no replay native | 0 | 0 | ≈0 | 0 | −.0990 |
| no replay typed | 0 | 0 | ≈0 | 0 | −.0661 |
| duplicate | 0 | 1.203 | .0372 | ~1 | −.7641 |
| typed | +.5159 | 1.312 | .0448 | 1 | −.8412 |
| rotated | +.5833 | 1.311 | .0437 | ~1 | −.7792 |

Native Flat `_language_score_context` (flat.py:3455–3522) computes token evidence softmax, weighted normalized 64D token-code superposition, returns **unit normalized** vector for any non-flat candidate scores. Zero/flat scores return exact zero. In `_language_token_components` 3132–3207 fallback is `normalize(cue)*apical_resonance`; a nonzero replay score-context **replaces**, not gently modulates, that source cue (`apical_context = replay_context * apical_resonance`); feeds native Mesh sum and temporal vector. Thus real moderate .04 entropy confidence and matched small writer increments still trigger a unit-strength direction switch. Actual cosine replacement versus original cue median duplicate .219, typed .182, rotated .197. This is measured sharp direction replacement correlated with complete EOS collapse, **not yet proof that norm alone causes it**. Context code semantics and nonlinear native physiology may both matter. All replay arms changed first physical state/read/full scores 16/16, lost all6 previously correct results, gained zero; all16 immediate EOS. Genuine learned EOS event itself survives, content lost. No further tuning on this held cohort. Candidate next experiment G14: actual source-preserving bounded residual vs pure amplitude-scaled replacement, exact zero-score fallback, matched source-angle/norm and deranged sham, confidence gate calibrated without target labels on independent source split; earlier content retention and free continuation/EOS separate.

## Reproducibility

Initial launch failed mechanical exact helper import `tools` before owner, retained `failures/3567.initial_missing_helper.log`; retry only appended exact Blue root helper after pinned runtime in PYTHONPATH; same source/seeds/code. Raw SHA-256 `ef53812de3f06bfb922f574f29dd9e86ea76ccd8efd67d9bab36c9453c5ad078`. Lossless split gzip archive `results/G10B_3567_RAW.jsonl.gz.part00..02`: `cat ...part* | gzip -dc > 3567.jsonl`. Independent `audit_g10b_native.py` passed actual raw exact source/registered trace, writer/W chain/dose and full physical/score/cue/owner audit. Additional `analyze_g10b_transport.py` independently computes actual native apical/fused score geometry and full-vocabulary margin from exact raw scores. Audit JSONs/logs and manifest. Native training status, all failures and negative results retained.
