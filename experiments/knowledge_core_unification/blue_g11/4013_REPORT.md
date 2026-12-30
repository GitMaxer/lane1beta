# G11 — восстановление различимого нативного CA3 onset cue

**Seed4013: положительный результат в одном заранее зафиксированном нативном CPU опыте.** Четыре arms от одного побитово восстановленного pristine 4×256 owner, полный GPT‑2 BPE 50,257. Точный native runtime SHA256 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Существующий native writer/физиология/правило токена не изменены; новый слой только экспериментальный source-qualification seam. Main/default не изменены.

## Механизм

G8 seeds4001/4003/4007 показал 18/24 точных нативных ответов после обычных A, каждый seed A6/8, B не начат. Tan/red сохранялись как разные фактические первичные BPE, но сливались в одном векторе CA3 при записи/чтении. Оба реальных вида запроса давали одинаковые физические траектории и полновокабулярные оценки. G11 v2 до начала испытания фиксирует четыре arms: stock, key-only actual native subset admission+G7 provenance, source-dependent 0.35 rad tangent до реальной cleanup/prepare/write, common-role source-independent 0.35 rad matched sham с той же key admission. Source key и направление получены из наблюдаемого literal UTF-8/BPE span и роли свойства; teacher response IDs, logits, fitted readout или скрытый правильный ответ в маршрутизацию не входят. Неизвестный/пустой eligible key использует настоящий native no-bank result, без глобального чужого row. G7 возвращает только фактически выбранный подтверждённый row; неподтверждённый apical witness не переадресуется. Сам native writer сохраняет переданный организму подготовленный вектор. Pos0 apical cue берёт actual stored row vector, без внешнего token/logit injection.

## Измеренные результаты

| Arm | Exact free + learned EOS /8 | Held /4 | Both red/tan train+held | Native CA3 rows | Actual W path |
|---|---:|---:|---|---:|---:|
| Stock | 6 | 3 | neither | 6 | 39.38178 |
| Key only | 6 | 3 | neither | 8 | 39.67100 |
| Source cue | **8** | **4** | **both** | 8 | 39.56358 |
| Common cue sham | 6 | 3 | neither | 8 | 39.52483 |

Все 32 post-read first positions eventful, до обучения 0/8 exact каждый arm. 72 lessons/720 физических train ticks per arm, 2,880 total; 548/576 actual native scored teacher positions (136/138/136/138), 288 actual CA3 write→trace joins. 424 реальные evaluation ticks, 132 actual full-vocabulary FP32 score arrays независимо декодированы: zero winner/rank mismatch, raw SHA exact. Native stock harness parity два источника PASS. Полное восстановление исходного owner/W/clock после каждой руки. Runtime 1155.637s, peak RSS 948168KiB, exit0.

Actual W path source vs common sham difference **0.0979294%**, проходит заранее закреплённый ≤5% критерий (не равенство биологической энергии или итогового W displacement). В обеих cue arms 120/120 фактических transport применений; angle .35 rad с максимальным отклонением <9e-9, относительная ошибка нормы ≤1.78e-8. Key-only и common-sham различают дискретные rows и восстанавливают unique real apical trace, но tan/red actual pos0 vector совпадает: cosine1, первый SLL read и полные first scores точно совпадают в обеих обученной/held форме. Source-cue: cosine .8857716/.8856123; фактические G7 selected row, native returned unique apical context и native pos0 cue совпадают по подтверждённому адресу; первый read и все first score bytes различаются. Для обеих red/tan пар 0/9 aligned physical frames равны в source-cue (stock 9/9, key-only/sham 5/9). Собственные tan и red full-vocab winners и естественный EOS в обеих формах правильны. Минимальный margin по всем 16 точным content/EOS позициям source arm +.48093; результат не из-за tie. Positive one-seed prereg gate, не общий causal guarantee.

## Ограничения

Источник — видимое свойство цвета в тексте; грамматика роли и source key явно заданы, heldout новое выражение знакомого свойства. Это фактическое восстановление видимой source-conditioned acquisition, **не скрытое знание, не самостоятельный parser, не общий ответный перенос, не A→B retention и не SWR replay qualification**. Нужна независимая заранее зафиксированная свежая реплика 4019 (и/или 4027 без отбора) перед дальнейшим скрытым source test; никакого включения default или научного вывода из незавершённых прогонов.

## Воспроизведение и доказательства

- PREREG.md, run_g11.py, test_g11.py — frozen v2, шесть actual-native-method component tests без whole owner. Первоначальный v1 никогда не запускался; v2 до данных уточнил отказ от глобального apical fallback.
- audit_g11.py — независимый stdlib анализ исходного raw, без нового owner. 4013.audit.json — exact output. Manifest фиксирует raw SHA, xz stream и все части; полный raw lossless, не редактирован.
- Восстановление: cat 4013.raw.jsonl.xz.part* | xz -dc > 4013.raw.jsonl; sha256sum 4013.raw.jsonl; python -B audit_g11.py 4013.raw.jsonl. Проверить raw SHA 4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98, 4,729 JSONL lines.
- Privacy scan 66,833 non-binary string values: zero matches for credential prefixes, sensitive key names, emails/URL credentials or private absolute paths. Base64 numeric tensor payloads excluded from textual scan; synthetic fixed prompts and numeric receipts only. Не утверждаем абсолютную гарантию против произвольных данных.
