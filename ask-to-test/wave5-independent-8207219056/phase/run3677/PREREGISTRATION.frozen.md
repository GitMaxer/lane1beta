# Ask to Test — независимый Wave5 phase+slack, seed3677
Фиксация до создания организма. Исходная Wave5 `222ecf8da2bfefef2aa0f13bc231c1d1cec9347c`; реальные деревья ziwago и training идентичны e6b2d20; все blob и helper SHA-256 в source_pins.json. Нативный интерфейс 4×256 CPU, 50257 токенов, GPT-2 assets с проверяемыми SHA. Один свежий заранее выбранный seed3677; новые лексические элементы Kevin/Brian/Edward/Steven → rose/lime/ruby/gray, известные однотокенные ID проверяются фактическим кодировщиком; не предыдущие 3281/3299. Без замены seed, без нового подбора после результатов.

## План
A96: три сбалансированные волны по 32 train-only примера; ровно 960 физических тактов. До обучения и после свободный A24 той же нативной политики, включая восемь независимых по сочетанию и шаблону heldout. Необходимо A24/24 включая реальный обученный EOS, без eventless и не все правильны до A. Иначе явное A_NOT_QUALIFIED; B не запускается. Не считать заранее предъявленное содержание имен доказательством самостоятельного role parsing: role witness тот же Blue, все варианты имеют одинаковый доступ. Нет целевой фазы/EOS-маски при free generation.

На строго приобретенном A один и тот же owner, W, полное состояние CA3/sidecar, RNG, clock и обучаемый словарь восстанавливаются точно между четырьмя B96 режимами:
1. исходный slack без dose cap, **только train-only calibration**, без итоговой оценки.
2. slack_capped (обычная slack защита старого train-only margin).
3. phase_capped (тот же механизм + Blue06 нативный локальный ONSET teacher/EOS contrast).
4. sham_capped (та же slack, одинаковый norm/angle отклонения ошибки от нативной, но deterministic sparse distractor tangent вне настоящих teacher/EOS; в STOP все обычные ошибки). Sham не использует heldout; фиксированный SHA lesson/position.

Калибровка определяет общий **заранее выбранный 65%** каждой реально измеренной суммарной фазовой L2 path length W, не requested norm и не финальный displacement. Одна общая цель для всех трёх arm; cap применяется только нативным W writer (уменьшает направление), реальные округленные FP32 delta L2 из точного native writer, сверка с position observer для каждой позиции, в том числе eventless; последние события могут оставаться без W update после достижения общего бюджета. Нельзя увеличивать норму/создавать события/добавлять обучающие примеры/подстраивать target после результата. При underfill любого arm более max(2e-4,1e-5×target) в любой фазе или при pairwise spread выше такой же границы по фазе либо общему total — сравнение НЕ квалифицировано как equal dose. Различное распределение по времени и количество реальных событий остаётся ограничением, публикуется раздельно. Это matched total path length, а не утверждение равной энергии, физического состояния или итогового W displacement.

Primary outcome: полновокабулярное точное свободное A24/B24 (первый токен + естественный обученный EOS), A/B heldout и конкретные удержанные A ответы; superiority phase против slack и sham, без ухудшения A. Строгий joint A24/B24 отдельно. Отрицательные и неполные результаты сохраняются. Дополнительно teacher-correct-prefix STOP (диагностика, не free result), реальная доступность событий, полные scores, authority negatives, per-wave dose, total/terminal W, physical receipts. Одного seed недостаточно для обобщения и default.

## Запуск
```bash
./launch.sh --check
./launch.sh /absolute/path/fresh3677.jsonl
python audit.py /absolute/path/fresh3677.jsonl --out /absolute/path/fresh3677-audit.json
```
Загрузка owner ещё не производилась при prereg; component only. Сначала CPU. Нет изменения Blue/main, push, затрат или заявлений GPU.
