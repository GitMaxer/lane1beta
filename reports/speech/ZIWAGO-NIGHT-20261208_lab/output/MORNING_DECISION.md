# ZIWAGO NIGHT — утреннее решение

Дата: 2026-12-09

## Решение

Production и checkpoint не менять. Ночной эксперимент подтвердил сильное преимущество многокадрового Mesh-контекста на двух seed, но проверенная лабораторная ветвь использовала явное межтокенное окно, которого нет в текущем production SLL. Это ещё не доказательство улучшения полной production-генерации.

Следующий приоритет: paired test на production IntegratedOrganism → NeuroMesh → SLL с настоящим tokenizer. Сначала сравнить текущий dwell-only путь и окно последних четырёх физических кадров при одинаковых входе, состоянии и замороженных весах. Затем, если forward-сигнал повторится, сравнить эти же ветви с существующим локальным SLL.learn. Centering оставить отдельным следующим фактором; не добавлять сразу Z или self-training на собственных argmax.

## Выполнение и ресурс

- ZIP SHA-256: 9f689ec15767df5a06d7471f1e4f5f98fb10f1855cd4fa8c1919c89a2b14ab3f; внутренний manifest: 51/51 файлов совпали.
- 11/11 адресных тестов и первичный mock orchestration прошли. Mock не считается научным результатом.
- Launcher preflight PASS. Все 8/8 основных защищённых запусков завершились COMPLETE и прошли независимый rescore PASS. Использовано 8 из 10 слотов; резервы не использованы. Чекпоинт не загружался, production не менялся.
- CUDA отключена. Максимальный измеренный cap около 3.09 GB; фактическое время child: capacity 6.2–6.35 s, language/cold 13.7–14.0 s, retention 8.2–8.3 s. Timeout 120 s, внутренний deadline 100 s.
- Raw JSONL: capacity 233 записи на seed; language/cold 1491; retention 607. Цель не входила в forward; rescore проверил tick IDs, replay, W/Z цепочки и free-run stream. Во всех генерационных prediction records stale-only emission = 0.

## Главный результат: окно кадров

Одинаковые физические потоки, замороженные Mesh/Z/R, ridge head только на TRAIN; по 64 held-out и 64 reserved примера на seed; все eventful.

| Seed | Представление | Held-out | Reserved |
|---|---|---:|---:|
| 20263300 | Последний кадр | 29/64, NLL 1.3675 | 29/64, NLL 1.3690 |
| 20263300 | До 4 кадров | 50/64, NLL 1.1118 | 47/64, NLL 1.1163 |
| 20263301 | Последний кадр | 17/64, NLL 1.3751 | 18/64, NLL 1.3666 |
| 20263301 | До 4 кадров | 58/64, NLL 1.0763 | 57/64, NLL 1.0740 |

Прирост одинакового направления на обоих seed: +21/+41 held-out и +18/+39 reserved. Это реальный сигнал последовательностной информации в физических кадрах при неизменном Mesh forward. Но задача — небольшой десятиклассовый композиционный корпус, не естественный язык и не полный организм.

## Обучение и свободная генерация

Warm arms начинали с train-only ridge readout и получили 144 существующих локальных update. Test содержит 18 токен-позиций, свободный генерационный split — 6 последовательностей на seed.

| Seed | Ветка | Test до → после | Free exact до → после |
|---|---|---:|---:|
| 20263400 | window_W | 11/18 → 6/18; NLL 2.0289 → 1.8439 | 1/6 → 0/6 |
| 20263400 | center_W | 12/18 → 11/18; NLL 2.0909 → 2.0688 | 2/6 → 1/6 |
| 20263400 | center_WZ | 12/18 → 12/18; NLL 2.0909 → 2.0595 | 2/6 → 2/6 |
| 20263401 | window_W | 10/18 → 6/18; NLL 2.0885 → 1.9062 | 1/6 → 0/6 |
| 20263401 | center_W | 9/18 → 8/18; NLL 2.1490 → 2.1262 | 1/6 → 1/6 |
| 20263401 | center_WZ | 9/18 → 8/18; NLL 2.1490 → 2.1153 | 1/6 → 1/6 |

window_W снизил NLL, но ухудшил top-1 и обнулил free exact на обоих seed. NLL без top-1/free-run вводит в заблуждение. Center_W лучше сохраняет исходную генерацию, но не показывает устойчивого улучшения. center_WZ не подтвердил воспроизводимую выгоду Z.

Cold centered обучение не реплицировалось: seed A закончил на 7/18 test и 1/6 free exact, seed B — 2/18 и 0/6. Replay немного снизил NLL на обоих seed, не улучшил top-1 и не улучшил генерацию; на seed A free exact упал 2/6 → 1/6.

Полный независимый пересчёт: [independent_analysis.md](independent_analysis.md) и [independent_analysis.json](independent_analysis.json). Сырые трассы: output/jobs/.

## Production-граница

Текущий production SLL уже использует все кадры одного IntegratedOrganism.present dwell (4 temporal bins, 516 features). Явная история прошлых токенов в SLL не накапливается; рекуррентное состояние Mesh остаётся живым. Поэтому ночной window-эффект относится к дополнительному межтокенному readout-окну, которого в текущем SLL path нет. Карта точных путей и source hashes: [actual_route_map.md](actual_route_map.md).

Код кандидатов:

- [token_frame_window.py](candidates/token_frame_window.py): forward-only buffer последних физических кадров, monotonic ticks, sequence reset, явное branch-state и отдельный свежий event gate. Chemistry/eligibility специально не входят; нельзя передавать эти snapshots в learn.
- [centered_sll.py](candidates/centered_sll.py): center только по eventful TRAIN features без target labels, один unscaled mean, одинаково проходит predict/learn, OFF по умолчанию, state экспортируется.
- [DECISIVE_EXPERIMENT.md](DECISIVE_EXPERIMENT.md): протокол и критерии следующего парного эксперимента.

Ограничения: полный организм и checkpoint не загружались; natural-language generalization не проверена; warm free generation остаётся слабой (не более 2/6 точных test продолжений на seed). Production, checkpoint, физиология, правила обучения и веса не менялись.

Перед следующим запуском нужны corpus с project tokenizer, split по непересекающимся семействам, отдельный разрешённый ресурсный слот и protected limiter/watchdog. Ночной primary budget использован полностью; резервные R1/R2 не являются дополнительными научными слотами.
