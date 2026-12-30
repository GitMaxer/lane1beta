# V39b addendum — один mean на всю эпоху (detached, 4213)

После полного V39b (`769aaf22`), без нового native owner/обучения. Проверены SHA256 точных собственных disposable A/B checkpoints и полного native raw, extracted W_A/W_B hashes совпали с нативными owner stamps. Не проверялся reload whole owner: только numeric W tensors. Re-score `r_A W_A`, `r_B W_B`, `(r_B+cross-fitted mean)W_B` воспроизвёл реальные 24+24+24 full score arrays поэлементно точно. Не реконструировались W из hash. Скрипт `global_mean_detached_4213.py` использует только свой ранее сохранённый checkpoint и отказывается от иных SHA.

## Уточнение механизма

Все двадцать из 22 ошибок старого first token stock — вторжение двух B-токенов 6616 и 22950, не premature EOS. Cross-fitted mean восстанавливает двадцать, у двух недостаточно margin (одна ошибка other token, одна EOS). У 4211 в другом owner dominant failure был EOS. Для следующего научного теста считать target vs максимальный конкурент, отдельно B intrusion, EOS, other, no-event; не подгонять под два ошибочных held silver.

## Две фиксированные политики без выбора dyad на этапе read

Каждый ранее fitted independently CAL mean применяется ко ВСЕМ 24 старым observed query, не выбирая вектор на основании текущего dyad или результата. В таблице — 22 genuinely prior exact first-token cases. `Held` только dyad, не входивший в FIT/CAL конкретного вектора; `FIT/CAL dyad` знакомый по калибровке, не независимый. Никакого отбора лучшего по held, обе политики показаны.

| Политика | Все prior | Независимый held dyad | Знакомый FIT/CAL dyad | Median target−best competitor (all) |
|---|---:|---:|---:|---:|
| Stock | 2/22 | — | — | −0.6859 |
| Cross-fitted native mean (повтор first-score) | 20/22 | — | — | +1.1127 |
| Fixed mean trained on R24/R26 | 21/22 | 10/10 R20/R22 | 11/12 | +1.5319 |
| Fixed mean trained on R20/R22 | 20/22 | 10/12 R24/R26 | 10/10 | +1.2952 |

Один mean на всю эпоху **вычислительно достаточен на данных этого owner** для почти такого же first-token восстановления, но all22 смешивает held и знакомый dyad; сравнительные fixed результаты постфактум. Не объявлять на 21/22 новую native efficacy, не выбирать этот mean по held. Cross-fitted 20/22 full complete answers осталось единственным реально нативно исполненным read result. Дальше — одна поправка с address-disjoint CAL в новой source-disjoint когорте, без внешнего dyad выбора, отдельный блоковый sham, реальный full rollout и B parity. Точный конфликт `(row,q)` старой и новой записи требует явного стресс-контроля: один адрес сам по себе не различает значения, и при неопределённой принадлежности нужно abstain. No new training, no main/shared modifications.

Reproduce: `python global_mean_detached_4213.py --raw <complete-native-receipts.gz> --checkpoints <own-exact-disposable-path> --out result.json`. Checkpoints/raw retained privately for owner; source code and compact result here only. No raw target leakage in fit; token IDs used solely in evaluation. No public checkpoint upload.
