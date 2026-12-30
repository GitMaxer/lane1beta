# V17d — фактический A96 (CPU seed3719), приобретение частичное, NO B

Фактический терминал A_NOT_QUALIFIED_NO_B, exit0, 466.7837s. Точный исходный raw owner восстановлен в конце; в отличие от механического V17b pilot, здесь полноценная заранее заданная A96 попытка. 0/24 → 12/24 exact content+natural EOS; strict 24/24 отказ. B обучение, P18 reference/B repeat, position guard, known rowless/unknown full pipeline диагностика на acquired A не начаты. Никакого активного phase, slack, candidate W, release.

| Этап | Actual lessons | Physical ticks | Ordinary scored |
|---|---:|---:|---:|
| A wave 1 | 32 | 320 | 62/64 |
| A wave 2 | 32 | 320 | 57/64 |
| A wave 3 | 32 | 320 | 61/64 |
| Всего | 96 | 960 | 180/192 |

Native source writer 96/96; raw cap chunks 192; независимый аудит проверил фактическую последовательность каждого physical frame 1...960 без потери, в том числе wave raw cap event counts704/640/640 (старый whole-wave cap512 был бы недостаточен). Прежний cap не увеличивался, teacher wave boundary/ordered roster неизменны.

Actual свободные pre/post: 24/24 событый pre (96 ticks), 24/24 событийны post (215 ticks), 96 полных массивов score FC 50,257 байт-в-байт SHA и независимый native argmax проверены. Pre EOS0/24, post natural EOS24/24, немедленного EOS нет. Все post действительные собственные source rows. Разница — содержимое, не доступность события/EOS. 

| Скрытая идентичность / badge | Правильное выражение | Target rank | Margin первого токена |
|---|---:|---:|---|
| R20 amber (36505) | 6/6 | 1 | +0.284…+0.769 |
| R22 pink (11398) | 0/6 | 2 | −0.811…−0.396 |
| R24 silver (8465) | 0/6 | 2 | −0.198…−0.027 |
| R26 gold (3869) | 6/6 | 1 | +1.628…+2.248 |

Каждому ref принадлежат 3 sender+3 recipient, 4 TRAIN и 2 held grammar source. Gold выигрывает все остальные 12 случаев, даже при сохранённых собственных 16 source-specific rows. Это локализация identity/label expression, не чистой роли или grammar и не доказательство причинности. Отсюда проспективная дополнительная строго ordinary A192→A288 проверка (тот же exposed seed, не независимая репликация), но эту завершённую A96 отрицательную запись не изменять.

Lossless raw gzip 63,292,258 исходных байт: raw SHA256 c9a82cc60dbadb8ee84145b91c66184b52df8ac0f058ec3fc4dc6e442244783c, gzip SHA256 51e462b419fe131a69a6286a996df90d927a3323e1dc513bb4bc292b15a464bb. Независимый streaming audit проверяет полные physical/frame timestamps, score bytes и источник каждого свободного ответа. Raw owner terminal assertion, не независимое воспроизведение отсутствующей full snapshot. Воспроизведение исходного прогона V17D_ACQUIRED_STOCK_PROTOCOL_RU.md. Аудит:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v17d_actual.py results_v17d_actual/3719-A96.jsonl.gz --out /tmp/3719-A96-audit.json

