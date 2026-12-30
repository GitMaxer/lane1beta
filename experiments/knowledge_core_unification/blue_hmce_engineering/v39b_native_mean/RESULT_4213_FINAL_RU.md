# Blue V39b — полная нативная проверка адаптивной компенсации дрейфа (fresh4213)

**Итог: положительный причинный результат на уровне нативного чтения; не production release.** Program terminal `ACTUAL_V39B_READ_ONLY_COMPLETE` с `original_restore=true`, `W_changed_by_candidate=false`, `native_training_candidate=false`. Исходный frozen protocol `986c7db594072b78692deb9f9db057d7a75ee6f3`, interim evidence `0cbb2627297c0f14550a0b79a95e042def0dfd1d`. Blue research only; shared multidimensional 68afe63b, main без изменений.

## 1. Реальное обучение и свободное выражение

Свежий disposable seed4213, 4×256 CPU, точные pinned V17 runtime и GPT2 assets; Torch 2.16.0+cpu, NumPy2.3.5. Та же source registry, не source-disjoint. 9 обычных нативных волн: A192/B96, 288 уроков, 2880 физических тактов, 576 teacher receipts. Никакого mean/sham во время обучения. A pristine 0/24, A192 22/24 complete content+natural EOS; 7/8 новых формулировок. После B stock прежние q и CA3 row побитово одинаковы 24/24, все первые события доступны. Однако удержание прежних A 2/22.

| Actual native post-B | Удержание ранее освоенных A | A все | B все | B exact stock parity / B transport |
|---|---:|---:|---:|---:|
| stock | 2/22 | 4/24 | 18/48 | reference |
| mean | **20/22** | **22/24** | **18/48** | **48/48 / 0** |
| block sham | 2/22 | 4/24 | 18/48 | 48/48 / 0 |

Mean восстанавливает 18 ранее освоенных полных ответов (15 distinct addresses prior, 13 distinct retained vs2 stock/sham), не теряет ни одного из двух stock-retained. Среди prior A grammar восстановлены 7/7, у stock/sham 0/7; обе формы A, ранее не достигшие complete, также стали exact (A_all22/24). Все A mean и sham — 24/24 естественный EOS; все B 48/48 EOS, 18/48 complete. B acquisition от 0/48 до 18/48 произошёл обычным обучением до intervention: 8/16 train, 4/16 new pair, 4/8 grammar, 2/8 both, 10/32 held. **Не считать это улучшением приобретения B**: кандидат применён только при чтении A. На B у mean и sham 0 активных коррекций, 48/48 полных scores, физических trace hashes и фактических решений идентичны stock. Никакого нового W update от кандидата.

## 2. Механизм и causality

- Exact address ledger из prior actual CA3 row+q; rowless, чужие/unknown rows, no-event, STOP abstain. Реальное первое `decoder_input` при eventful position0; no externally selected target, continuation/EOS не подменены. Cross-dyad FIT/CAL/HELD: оба CAL independently alpha1, FIT/HELD и CAL/HELD exact address overlaps 0; отдельные формулировки в одном dyad могут алиасировать. Fold назначен по заранее известному roster для cross-eval: ещё не endogenous router.
- Независимый аудит по actual committed score feature hash установил 24/24 пары: **первый stock read до вмешательства побитово одинаков у mean/sham**, transformed read hash совпадает с реально поданным в decoder; per-block dose matched max norm difference 5.55e−17. Обе руки реально коррегировали все24 A, различие обусловлено направлением; не event-availability, не большей нормой. Physical history до следующего токена не объявляется одинаковой после разных решений. Каждый free panel вернул exact owner/W/clock, terminal restore original owner прошёл.
- Detached exact W/read endpoint factorial, полные матрицы сохранены приватно в disposable snapshots. r_A@W_A и r_B@W_B воспроизводят actual full-vocab endpoint scores **поэлементно точно** (max error 0 на 48 проверках). Среди 22 ранее complete первый token: AA22, BB2, AB22, BA22, (r_B+mean)W_B20. Медианный target−EOS 2.514 / 0.735 / 2.010 / 1.660 / 2.016. Любой один прежний endpoint (read или W) достаточен восстановить first-token на данном владельце; совместное изменение W и read приводит к сбою. Это не уникальная суммарная декомпозиция, не доказательство training credit и не отдельная нативная генерация для cross-matrix arms. Настоящая native mean free arm 20/22 полных с EOS.

## 3. Семантические границы и следующий шаг

Один fresh seed4213 active candidate, предшествующий 4211 доказал повтор detached geometry, но active candidate не запускался. Нужен второй нативный seed/source-disjoint и B→A; сохранить точные адресные lifecycle witnesses (row recycle/epoch invalidation, unknown/novel) и исключить использование заранее известной fold membership в runtime. Упростить модель до одного independently CAL-qualified bounded mean, получаемого из небольшого source-only replay с известной эпохой владельца, проверить различие от block sham и от zero. Тестировать отдельно воздействие на native training/write и EOS; read-only rescue не заменяет механизм устойчивой пластичности. Не включать в default до независимой репликации. Выигрыш по B parity не доказывает, что никакой будущий training carry/переподстройка не пострадают.

## 4. Воспроизводимость / receipts

312 actual free rollouts, 597 actual full-vocab FP32 arrays verified (50257 scores); exact source/row, scores, physical evidence, matched correction norms and terminal restore. `audit_v39b.py` independent replay. Complete raw file privately saved for owner: `Blue-V39b-4213-complete-native-receipts.jsonl.gz`, 147,668,862 bytes, gzip SHA256 `d6a54b40d003a88266970987b7dd0cb42507959146bd9aa47b8aea3d1c926fc1`, decompressed SHA256 `51d734bcd27ef7bf30391856fe6fed16b371aaa9677d329eb0a49fc2bdd3b4e9`. `gzip -t` PASS. Full raw not duplicated in public repository; all compact exact case receipts, audit, frozen runner, numerical endpoint diagnostic, and checkpoint hashes in this directory. Disposable A-acquired and B96-owner snapshots retained privately, checksums fdca674978cac807bd596236b4d29a7b2a837a4eff1b471e59f456bcfad97e48 and d30a7c598408f4927ed7113c1a97b6f6c694dac6562a73addd9babec93920362. Serialized checkpoint load has not been separately validated; before reuse require exact original raw owner, source lease, RNG and clock restoration. This run's terminal in-process restore passed. No master/production checkpoint used.

`python audit_v39b.py <complete-raw.gz> --out audit.json` reproduces the final receipt verification. No GPU claim. Free CPU runtime completed inside 3300s guard. No merge or main change.
