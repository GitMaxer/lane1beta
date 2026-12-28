# CAM XLI — устранение pickle expansion в реально сохранённом replay checkpoint

**Статус:** экспериментальная explicit storage option. По умолчанию ничего не активировано; прежний bytes format сохраняет совместимость.

## Почему

XL уменьшил живой native event owner на 44%, но полный torch checkpoint немного вырос. Причина проверена на фактическом frame 81,308 B: при обычном torch.save bytes-carrier в ZIP получил data.pkl 122,301 B, полный маленький carrier file 123,553 B. Тот же битовый поток в CPU contiguous UINT8 storage: data.pkl 199 B, отдельный data/0 81,308 B, полный carrier file 82,822 B. Это особенность реально измеренной сериализации, не теория сжатия. Согласно документации PyTorch, torch.save по умолчанию использует pickle protocol 2, а отдельные native tensor storages записывает как отдельные ZIP members. Python protocol 3 добавил прямую поддержку bytes. Мы **не меняем глобальный протокол checkpoint**, чтобы не ломать native weights-only compatibility.

## Реализация

Тот же детерминированный XL frame, но при явном `storage_format="uint8"` хранится как один независимый contiguous CPU tensor uint8 с нулевым storage_offset, точным backing size. Отдельный format tag; проверка геометрии, dtype, device, размера прежде чтения, bounded frame decoder, полный независимый logical SHA и прежняя native event attestation. Не квантование FP32: восстанавливаются исходные биты. Вся матрица реальных activation traces материализуется только локально на время bounded replay; owner хранит только encoded block. Native standard self-contained checkpoint и исходная версия bytes остаются рабочими.

## Фактический matched эксперимент

Три seed 17/31/53, 130 физических исторических SLL event receipts, 268,320 B raw FP32. Один и тот же actual trained owner, независимый dense / bytes / UINT8 checkpoint, последующая native load и 16 actual local readout-only SGD updates на seed/arm: 144 фактических updates, 0 physical ticks/Mesh credit. Точное совпадение данных frame bytes, normalized anchor/post-state, каждого rounded W, всей current native conditional/free evaluation между тремя carrier. Источник SHA 0ff93f9107b7ccaf231e0a8309db06842cc2db5c3f9556cf6398ed175a460eed.

| Суммы 3 checkpoint | Dense | Bytes | UINT8 |
|---|---:|---:|---:|
| Accounted live owner, B | 445,356 | 247,782 | 247,917 |
| Full file, B | 21,817,259 | 21,839,191 | 21,715,893 |
| ZIP data.pkl, B | 1,795,198 | 2,109,571 | 1,739,562 |
| Unique archive storages (count) | 4,208 | 4,078 | 4,081 |
| Native storage payload, B | 19,180,440 | 18,912,120 | 19,158,294 |
| Exact compressed frame storage members | 0 | 0 | 3 |

UINT8 file **−101,366 B / −0.4646% vs dense**, −123,298 B / −0.5646% vs bytes. Учитываемые owner bytes **−44.33%** vs dense, плюс 135 B относительно bytes за 3 tensor headers. 130/130 source features освобождены. Exact frame total 246,174 B; каждый из трёх full ZIP содержит ровно один точный storage member. Двенадцать corruption/wrong logical pin negative decode trials (3 seed × 2 carriers × 2) отклонены; unit controls also wrong dtype/shape/offset. No performance or global scaling claim; compression changes nothing in native live tiny outputs, no evidence of improved language.

Raw [gzip JSON](cam_phase41_uint8_native_replay_storage_2026-12-28.json.gz) SHA a8b4deca46bac9284a01e6b21fff43eda4bdebcd376837cc1ebc234ddbb63ef9. [Independent audit](cam_phase41_uint8_native_replay_storage_audit_2026-12-28.json) SHA 6f0a248f85f6714f1850b63247860bb434b1b83de160edadcca8bc7126b9ab03. G3_tested=false; release_permitted=false.

## Источники

- [torch.save — default pickle protocol and torch ZIP](https://docs.pytorch.org/docs/2.16/generated/torch.save.html).
- [PyTorch serialization format and storages](https://docs.pytorch.org/docs/2.16/notes/serialization.html).
- [Python pickle protocols](https://docs.python.org/3/library/pickle.html).
- [ETHZ Compressed Latent Replays for SNNs](https://arxiv.org/abs/2407.03111), [Masui lossless rearrangement](https://arxiv.org/abs/1503.00638) — XL compression motivation; XLI specifically native physical storage format.

Regression: CPU contracts + CAM 3308 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
