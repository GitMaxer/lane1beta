# P8 — V12b actual phase witness 3601: строгий отказ на parity

**Фактический результат: FAIL, до teacher/free phase witness.** Исходный raw 2,285,084 bytes/35 complete records, SHA256 `9de22f4c5eed2f8cad44f9997e5773447277b2cb561045273f96700cdfcc68e8`. Native exit log original SHA256 `7476c803e6a47f7dcd9b05278aa26d4ee100f4adb1adefdf56fe550424231108`, сохранён sanitized traceback без локального пути. Реальный pinned source manifest `V12B_SOURCE_PINS_FROZEN.json` SHA256 `07f80c13a39c0d6c5b5c30894bedcf19f3f254a512b4990166829aec70b6795f`; сверены все22 donor hashes с actual start receipt. Только seed3601, bounded CPU, никаких новых native owners.

Два actual обычных учебных прогона по четырём непересекающимся source groups, bare и stock-observe, дозы одинаковы. Проверены exact BPE/source SHA, отсутствие teacher token literal BPE, 8 реальных writer positions/arm, одинаковые native target, prefix, scored, applied W norm, все actual native pair-credit bytes as JSON, и 40 physical training ticks в каждом. Bare не сохраняет полные read/score bytes, поэтому их cross-arm equality нельзя доказать. Observed arm: 8/8 full 516D teacher reads и full50257 score arrays, hash, actual argmax против native before-update receipt, target rank/score, source, tick positions, active zones, W chain/delta certificate validated. 8/8 teacher→writer read byte exact, gain exact, angle0, no cap. W norm sum2.50583332777 в обоих arms; actual final W equal, physical update counts sll8/dendritic8/hippocampal4. Actual first content pre-update 0/4, teacher EOS3/4 — диагностический pristine probe, не acquisition.

| Equality check | Status |
|---|---|
| Final W raw-byte SHA | exact |
| Native pre-update pair credit and applied update norms | exact |
| Native tick budget, update counts | exact |
| Runtime global RNG hash, organism Python RNG hash (post) | exact |
| Provenance record digest after exact observed_at normalization | exact |
| Full raw owner | different |
| Full normalized owner | **different** |

Raw owner bare `7551908337f223272c146cfb1554b2b99da89b4a36a81405edacf12a57a7cae4`, observed `944474c602a7aa771ca07528147ccbec5c9d8112082c5a157d93b47360ca0490`. After only four exact allowed paths `core.language_memory_records[i].observed_at`, pair ID joins and UTC validation, normalized hashes still differ: bare `2d90c6f72da1184f4c8052a2054dc65e4bd42c3b6c654f40433adfdd5c1ed873`, observed `0b96ff38e3b479d5f75c4cbde9871b554c6774d3883cbe6b78b40c4f4c2c20cb`. Exact mismatch list independently recomputed: `['normalized_owner']`. No silent normalization of another field.

Поскольку raw не содержит обе полные runtime trees, невозможно локализовать точный оставшийся отличающийся leaf или утверждать доказанную pre-restore RNG equality по отдельным восстановленным snapshots: исходный owner/W/tick и actual matching training doses доступны, pinned runner имеет внутренний restore guard, а конечные RNG hashes наблюдаемы. Этого недостаточно для утверждения "изменился только timestamp". Actual source preparation hook вызывает дополнительный encode_text; это одна из проверяемых гипотез (но источник уже был preflight), не установленная причина. В исходнике native elapsed используется для возвращаемой telemetry, что само по себе не даёт разрешения отбросить runtime leaf. Следующий квалифицированный diagnostic: same initial owner, сравнение hash на уровне top-level runtime branches, затем exact различающиеся leaf paths с bounded witness, отдельно проверить prepare-only и writer-only wrappers. Не удалять fields из strict equality без доказательства metadata-only. 

Ни одного free panel, actual same-owner teacher/free pair, physical input comparison или calibration join в raw. **Не следует делать вывод о teacher/free discrepancy, вмешательстве observer в физиологию или эффективности V12 geometry**. Gate корректно остановил дальнейший этап, status FAIL/release_permitted false. 

Воспроизведение (не создаёт организм):
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 audit_v12b_parity.py RAW.jsonl --out result.json
python3 -m unittest -v test_parity_audit.py
sha256sum -c SHA256SUMS
```
