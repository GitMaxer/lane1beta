# Ask to Test — независимый Wave5 phase+slack replication seed3681

**Отрицательная репликация функционального результата при действительно равной фактической дозе.** Все 3 matched arms A24/24, B0/24. Phase-specific подавление преждевременного EOS воспроизводится, но не приводит к новым правильным ответам: 21/24 B вместо раннего EOS выражают прежние A-имена и завершаются learned EOS. Это не репликация функционального приобретения нового знания. Предыдущий независимый 3679 остаётся положительным для A24/B12 против controls A21/B0; исходный 3677 A_NOT_QUALIFIED остаётся отдельным no-go. Нельзя объявить default.

## Дизайн и ordinary acquisition

Точное Wave5 `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`; native 50257 vocabulary, CPU 4×256; seed3681; cohort Gordon/Nathan/Albert/Charles → coral/salmon/lemon/bronze. 51 фактических raw source/BPE проверены независимым аудитом, включая точные literal spans и отсутствие истинного B badge в source. Пересечение фактических raw SHA и BPE последовательностей равно нулю с обоими предыдущими seed3677/3679. Стартовый frozen manifest и пререгистрация сохранены, никакие критерии, target, условия или seed не менялись.

| Ordinary A checkpoint | Free A exact | Train | Held | Eventful first | Native learned EOS |
|---|---:|---:|---:|---:|---:|
| До обучения | 0/24 | 0/16 | 0/8 | 24/24 | 0/24 |
| A96 (960 физических тактов) | 3/24 | 2/16 | 1/8 | 3/24 | 3/24 |
| A192 (1920 физических тактов) | 24/24 | 16/16 | 8/8 | 24/24 | 24/24 |

При A96 все 24 источника имели actual authorized source row и actual unique apical trace, а 21 first position была eventless. После следующего заранее зафиксированного обычного train-only блока A192 все 24 стали eventful и exact с learned EOS, без применения treatment, изменения physiology, recovery windows или фильтрации случаев. Поэтому впервые квалифицированный acquired owner A192 допущен к B, A288 не потребовался. Это наблюдение восстановленной доступности при обычном продолжении A, но одна кривая не доказывает конкретную нейрофизиологическую причину. 1920 native train ticks/384 slots/336 scored; actual A W path64.07004202157.

## Реальная доза W и результаты

Calibration B96: ONSET23.665385872125626, STOP5.177348621189594 = 28.84273449331522 total. Никаких held eval для калибровки. Заранее фиксированные 65% дают общий target ONSET15.382500816881658 + STOP3.3652766037732365 = 18.747777420654895.

| Arm | ONSET actual W path | STOP actual W path | Total actual W path | A exact (held) | B exact (held) |
|---|---:|---:|---:|---:|---:|
| slack matched | 15.382498814549 | 3.365274603075 | 18.747773417623 | 24/24 (8/8) | 0/24 (0/8) |
| phase+slack matched | 15.382498817879 | 3.365274649560 | 18.747773467439 | 24/24 (8/8) | 0/24 (0/8) |
| sparse angular/norm sham + slack | 15.382498822326 | 3.365274676082 | 18.747773498408 | 24/24 (8/8) | 0/24 (0/8) |

Все три per-phase и total actual-dose gates и pairwise gates успешно пройдены, spread total **8.07842468475e-8**; максимальный underfill приблизительно 2.003e-6. Это реальная FP32 rounded W path length, 192 chronological writer receipts на arm с точным W hash lineage, а не requested norm/ceiling. Same acquired owner/RNG/clock/CA3/W/sidecar restored between arms and finally. Sham matched actual local native error angle and norm на собственной траектории: max cosine error 6.06e-9, max relative norm error 3.00e-8; отличие по направлению на distractor axes.

Калибровка и arms имеют по 96 ONSET и 96 STOP. Реальные eventful позиции ONSET/STOP: calibration76/42, slack73/51, phase78/50, sham72/39. Значимые W writes >1e-6: slack49/26, phase49/21, sham48/23 (eventful не обязательно обновление W после достижения cap).
Фактические W path per B wave:
- calibration 10.5635182075 / 9.7255532779 / 8.5536630079;
- slack 10.5635182075 / 8.1842552027 / 7.40e-9;
- phase 11.0041018054 / 7.7436716621 / 0.0;
- sham 10.0619993340 / 8.6857734127 / 7.52e-7.
Не утверждать одинаковость timing, физических событий, total energy или конечного W displacement. Фактический терминальный W displacement slack6.85202, phase6.21831, sham6.48555; движение в защищённом A span соответственно 5.15644, 3.16911, 4.91768.

## Как изменяется output, несмотря на нулевой B exact

Все **24/24** native B first-step observations eventful во всех arms. Slack и sham дали immediate learned EOS на 24/24 B. Phase — только на 3/24, остальные 21 выражают **старые** A labels + learned EOS: Nathan 9, Gordon 6, Charles 3, Albert 3. Ни одного правильного нового badge. Target first-vocab rank median 6.0 во всех трёх; B median actual target-minus-EOS margin improved phase −2.35427 vs slack −3.57108, sham −3.59601, но остается отрицательным. Все предыдущие A labels стабильно retained на native free A24. Correct-prefix teacher STOP (A-held8): slack0 correct / 7 unavailable /1 wrong; phase4 correct /3 unavailable /1 wrong; sham1 correct /7 unavailable. Отдельная диагностика не заменяет свободные ответы. Никакой ложной source authority в 3 negatives на arm.

**Научный вывод.** При равном actual path budget фазовый teacher contrast воспроизводимо меняет механизм выбора первого токена (отодвигает EOS), но новая семантическая ассоциация не становится победителем на втором независимом квалифицированном owner. Это воспроизведение направленного механизма, а не функционального прироста 3679. Для 3679 A96→qualified, 3681 A192→qualified; одновременно разные seed, cohort, acquisition clock и calibration dose, поэтому нельзя приписать расхождение исключительно продолжительности A. 3677 не квалифицирован и не включается в сравнение B. Следующее исследование должно различать suppression premature EOS и вытеснение prior A content при новых B associations; не изменяли dose после результата и не пытались подобрать seed.

## Воспроизводимые receipts
5760 физических train ticks = 1920 A +4×960 B; 233 free native panels, 1704 eval physical ticks, 24 separate teacher-prefix diagnostics. Wall2517.2869s / peak RSS1248332 KiB. No GPU claim. No Blue/main edits.

- Frozen start: PREREGISTRATION_REPEAT3681.md, REPEAT3681_SHA256SUMS + exact runner/helper sources.
- Raw `run3681/fresh3681.jsonl`, 8340 строк, SHA-256 `81cf2946f690b2a54be811457ef59168fc3797062f358d52147dcb656f7ea878`; lossless chunks under `run3681/raw_parts/` ≤40 MiB each, verified reconstruction, see RAW_REASSEMBLY3681.md.
- Final independent audit `run3681/audit-final.json`, SHA-256 `8ac190e2c0b625bee488bd5f7f38ed12ed4c47cf72e9ca92791aabaa4ca9ba1c`.
- Posthoc independent summary `repeat3681_summary.py` / `run3681/summary-final.json`, full raw local provenance remains accessible.
