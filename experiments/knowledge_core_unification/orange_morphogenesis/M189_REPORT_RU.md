# M189. Одно наблюдаемое человеческое описание → другое реальное описание того же движения
Физический clip уже наблюдался с первой естественной подписью; остальные реальные подписи не использованы при записи в галерею и тестируются одной lexical cue. FIT/CAL/HELD subject groups disjoint, модель cue→physical latent обучена только FIT, смесь similarity cue и physical prediction выбирается CAL. Хэш BPE стабилен по ID токена, не меняется при расширении vocabulary. Нет авторских парафразов, нет утверждения о независимых annotator identities (не содержатся в данных).
6 панелей: 93 alternate, 47 exact first-caption и 79 out-of-gallery captions.
| geometry | alternate top1/93 | top3 | strict correct/wrong |
|---|---:|---:|---:|
| native64 |32|67|2/0|
| native position64|25|53|1/0|
| position-HDC512 |22|45|0/0|
| BPE-HDC512 |35|57|0/0|
| BPE TF-IDF |38|62|0/0|
Strict CAL отверг 79/79 предъявленных out-of-gallery для всех arm, но отказал почти всем alternate. Слабое приобретение на actual natural paraphrases: простой BPE lexical geometry наиболее полезен top1, native64 top3. Exact first-caption ungated 46/47 sparse, 45/47 native64; строгий gate специально калиброван на unseen alternative, не заявляем exact identity как понимание. Новые формулировки не квалифицированы для production. Более широкий официальный subset уже загружается. Источник https://doi.org/10.1089/big.2016.0028.
