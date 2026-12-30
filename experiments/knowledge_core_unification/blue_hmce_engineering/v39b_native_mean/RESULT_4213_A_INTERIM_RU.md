# V39b seed4213 — завершённый нативный A-контроль, B-паритет ещё в работе

Промежуточный артефакт: exact native source, frozen commit `986c7db594072b78692deb9f9db057d7a75ee6f3`, CPU seed4213 4×256, тот же V17 roster, не source-disjoint. 288 native lessons, 2880 physical ticks, A192/B96 обычного обучения закончены. A-pristine 0/24, A192 22/24 complete (включая 7/8 новых формулировок); 22 ранее выученные формулировки соответствуют 15 distinct exact CA3 row/q. В stock после B96 все24 old CA3 q/row неизменны, first eventful24/24. Stock A complete4/24, из 22 прежде приобретённых сохранены только2. B48-before 0/48; полный post B48 ещё не измерен в данном checkpoint.

## Причинное событие выражения на том же нативном владельце

| A post-B, read-only | Сохранившиеся ранее освоенные | Все A exact | Истинный learned EOS у 22 prior |
|---|---:|---:|---:|
| Stock | 2/22 | 4/24 | 22/22 |
| Same block norm sham | 2/22 | 4/24 | 22/22 |
| CAL-independent mean | **20/22** | **22/24** | 22/22 |

18 восстановленных строго ранее освоенных полных ответов, ни одного из двух stock retained не потеряно. Все 24 actual first reads были scoped и преобразованы для mean/sham. Mean применял только ранее наблюдённый exact row+q, actual position0/eventful; native W unchanged, exact owner/W/clock rollback каждого free evaluation. CAL alpha=1 в обоих cross-dyad fold, FIT/CAL/HELD row/q overlap zero. Нет target/teacher-forced response при free eval. Это **native causal read-only rescue of expression**, а не доказательство лучшего приобретения/удержания внутри тренера, автономного выбора fold или production kernel.

## Exact endpoint factorial

W_A и W_B численно сохранены в disposable state, original stock full-vocab scores из обоих endpoint совпали точно (max error 0 для всех 24), без реконструкции W. Для 22 ранее exact первый target выигрывал: r_A W_A 22/22, r_B W_B 2/22; r_A W_B 22/22 и r_B W_A 22/22, а (r_B+mean) W_B 20/22. Медианный target−EOS 2.514 / 0.735 / 2.010 / 1.660 / 2.016 соответственно. Таким образом, пока каждая замена одного фактора достаточна для прежнего first-token, совместные изменения read/W приводят к коллапсу; не считать это уникальной причинной декомпозицией или эффектом на EOS/нативную запись. В настоящей free generation mean повторяет 20/22 full answers, а не только first score.

## Receipts / ограничения

168 completed actual free observations, 318 full score tensors independently verified in `audit_v39b.py`; **это prefix before B-after**, без terminal, не финальный V39b. Full raw prefix saved privately for owner as `Blue-V39b-4213-complete-A-arms.jsonl.gz`, 84,546,418 bytes, gzip SHA256 `755d765656e8e332d28f557a690081f9af9ad9836f9410300d16260c92505be3`, decompressed SHA256 `4e2356f05ca7f1966839247fa0a00fd9ad4c86897d9ce429aa57a7e46f3f37cf`. Two disposable owner checkpoints privately stored, exact SHA/size in summary, no shared/master checkpoint. No public raw upload, compact exact score hashes / case outcomes and full endpoint table in JSON. Continue all B48 stock/mean/sham, require bitwise B score/physical/decision parity and zero B activation. No integration/merge until independent fresh trial and training-specific study. Main/shared unchanged.
