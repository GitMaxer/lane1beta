# M59 — числовая локальная поддержка, калиброванная по физическому соответствию
Wave16 6358798, HAPT [источник](https://doi.org/10.24432/C54G7M) CC BY4.0, те же десять blocked-grounded панелей M58. Numeric query только cue, same model and same held queries for all arms. Вместо root/child centroid similarity используется ближайшее реально наблюдаемое числовое cue в текущей inferred leaf. Independent CAL positive означает совпадение не только root, но и ближайшего raw effect child; unsupported and ambiguous observations negative. Global gate и local gate выбирают threshold по CAL без held; local требует≥2 positive, но мало CAL на leaf.

|arm|root верно|неверно|отказ|OOD false/300|semantic audit|физ. child match / child queries|
|---|---:|---:|---:|---:|---:|---:|
|global_physical_support|215|7|78|2|148|134/141|
|local_physical_support|252|8|40|24|186|168/175|
|old_root_child|289|11|0|7|220|195/215|

Не считать порог на малом CAL строгой гарантией; отдельно оценивать уменьшение false и цену покрытия. JSON M59_LEAF_SUPPORT_RESULTS.json.
