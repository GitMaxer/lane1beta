# G6 v3 — stage3 geometry vs stock, before completed sham

204,346,009 байт, 2914 полных записей, SHA256 `22bd626cd9b300567ee4652dd382fd44e59ac18c50f829e1ff14bb85fbfafce5`. Обе группы прошли строгий same acquired owner/W/clock restore после same 96 lesson/960 tick supervision. 28 target-held, prior-qualified subset20, newly-supervised-only subset8, unknown4 без метки.

| Показатель | Stock | Geometry |
|---|---:|---:|
| Total post relation exact |13/28|13/28|
| Prior-qualified held relation exact |8/20|9/20|
| New supervisor only |5/8|4/8|
| Distinct-target role pairs both exact |0/14|1/14|
| Prior subset both exact |0/8|1/8|
| Distinct-target literal query contrasts both exact |0/14|1/14|
| Old direct held exact |9/16|9/16|
| Strict prior direct refs retained |2/5|3/5|
| Newly strict direct refs |0|1 (R11)|
| Actual write positions scored |116/192|112/192|
| CA3 rows/cross-ref/cross-teacher |16/6/6|58/33/33|
| Actual relation + direct retention free ticks |256+150|279+149|

Сохранились R00/R01/R02 у geometry; stock R00/R01. Оба хуже собственных zero prior-qualified 11/20 и direct original13/16. Geometry фактически транспортирует все96 train queries, точный исходный cleanup pole совпадает96/96; 85/96 byte-exact prepared vs memory q, остальное наблюдаемая FP32 normalization. 28/32 held transport qualified, unknown4 abstain. Native training W-applied sum21.273945 против20.405735 stock, Mesh encoder applied.860314 против1.004330. Все32 relation и16 direct first eventful & learned EOS. Ни один post actual read/full scores не совпал stock bytewise; +23 native free ticks на relation post. 

Geometry даёт узкую прибавку +1 ранее приобретённый held relation, +1 строгий retained direct ref, +1 обе точные role/query pairs ценой −1 newly-supervised response и более раздутой, конфликтной memory. Общая accuracy и old direct exact не меняются, а retention всё ещё ниже baseline до relation training. До matched angular sham нет основания утверждать причинную специфичность. Отрицательная и положительная части сохранены раздельно.

Воспроизведение: `python3 audit_retry.py RETRY.jsonl --original ORIGINAL.jsonl --vocab GPT2/vocab.json --prefix-bytes 204346009 --out stage3_geometry_prefix_result.json.gz`; frozen source manifest SHA256SUMS_AUDIT_SOURCES_FROZEN.
