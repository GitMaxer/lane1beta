# M444–M446: независимая совместимость HMT‑3 и точный WTA stress

## M444 / M446 — отдельное размещение HMT, без подмены qualification

Current shared HMT‑3 `04f1bbfe` имеет 237 native files `abc047160…`. На текущем shared [Tests](https://github.com/GitMaxer/lane1beta/actions/runs/52994195159) останавливается Wave42 до тестов; отдельный [UKC native-components-cpu](https://github.com/GitMaxer/lane1beta/actions/runs/52994195165/job/164084082111) подтверждает три independent exact-runtime refusals (Purple p27 6, Blue hardened 10, Blue phase 2). Сами gates не изменялись.

В свежей isolated no-Git копии M444 восстановлен **точный ранее reviewed 233-file runtime** `87de8c34…`; HMT‑1/2/3 core modules перемещены вне native package byte-for-byte, HMT3 probe имеет одну явную перемену import path (вне native package). Ни один новый исходник не включается в ранее reviewed `ziwago`, native default не меняется. Результаты:

- 38/38 adapted HMT1/2/3 tests (15 subtests), включая реальную optional Flat rollback fixture, assertions unchanged. В новом shared runtime также 38/38 local, но это отдельный unqualified source.
- 3 seeds actual GPT2 address capture и штатный small Flat HMT3 diagnostic в каждом layout: 3072/3072 адресных строк, 122880 адресных значений и 196608 coordinates bit-exact; 12 exact paired probe arms per layout, 48 physical test +48 warm ticks per layout, все physical frame values/digests, score rows и response exact. 6 actual Flat constructions total. Controlled plane, не learning role.
- Unchanged old pinned consumer suites 18/18: 720 exact archived files independently checked; purple-p27 6/6, blue-hardened 10/10, blue-phase 2/2 (M416 ранее на HMT2-only layout; теперь HMT3 layout).
- M446: 278 exact tracked original `tools/probes` blobs archived from shared, официальный неизменённый `prepare_wave42_criticality_source_qualification --record wave42-criticality-b0481df` и import старого reviewed consumer **прошли** на **точном старом 233-file runtime**. Это не допуск текущего 237-file native package, не green Orange CI, не изменение digest/guard/pin.

**Review recommendation:** либо экспериментальные HMT modules остаются detached до отдельного native review и штатные approved consumers сохраняют точные байты, либо новый shared native runtime проходит независимую actual qualification и все три legacy pinned consumers отдельно. M444/M446 дают воспроизводимый comparator первого пути, но такое изменение расположения в shared должно быть решением maintainer; Orange current sync не откатывал.

## M445 — stress actual native WTA ties

3 новых full GPT2 inventories×3 waves: (1) genuine normal Hebbian learning from observed IDs, (2) deliberate adversarial all-equal micro_weights, (3) genuine Hebbian after equality. Tied cutoff in прямом WTA всегда fallback canonical native; auto chooses only computational method via fixed unique-weight ratio (not content). 18 092 520/18 092 520 exact source addresses, 28 948 032/28 948 032 exact coordinates across 9 waves; **551000 tied module windows** and 183980 native fallback keys. Normal direct .148–.188s, auto .167–.191 vs full2.189–2.339; stress auto native .404–.449s vs direct .453–.507, full2.04–2.24. 3/3 static hash metadata mutation refused. Stress is intentional numerical fixture, not typical biological state. No gate changed, 1 targeted actual tie/fallback test.
