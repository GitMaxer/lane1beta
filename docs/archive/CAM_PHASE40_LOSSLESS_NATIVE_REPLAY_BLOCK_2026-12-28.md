# CAM XL — точное блочное хранение фактического кортикального replay bank

**Статус:** экспериментальная опция для disposable native owner, по умолчанию отключена. Никакой квантования или генеративной реконструкции прошлого. Не G3.

## Механизм

В XXXVII был создан банк фактических supervised SLL event receipts: FP32 local readout vector, цель, физические tick IDs, manifest, source/architecture/vocabulary, feature/logit hashes. Здесь этот реальный owner получает компактный эквивалент: один data-only bounded frame, объединяющий метаданные и FP32 биты. Для матрицы \(X\in\mathbb R^{m\times d}\), \(B\in\{0,\ldots,255\}^{m\times d\times4}\) — байты FP32. Сравниваются три обратимых преобразования:
- raw \(B\);
- byte-plane перестановка \(B_{ijk}\to B_{kij}\);
- temporal XOR \(D_0=B_0, D_i=B_i\oplus B_{i-1}\), затем byte-plane; inverse prefix XOR.

Внутри существующего bounded binary frame (XXX) применяется zlib или raw, выбирается фактически наименьший вариант. Нет зависимости от нового codec package. Exact SHA256 исходного логического банка — независимый pin; при вызове readout-only replay происходит один временный decode всего малого блока и полная прежняя native receipt validation. Активная память владельца не содержит исходных 130 feature tensors. Нативный checkpoint сохраняет стандартную data-only ветвь; не изменена модель checkpoint format. Исторический replay по-прежнему не создаёт физические ticks или Mesh credit.

## Реальный нативный эксперимент

Три seed 17/31/53, общие фактические old/new train waves, 130 исходных SLL events и 268,320 B FP32. Сверка dense и packed native checkpoints, загрузка в того же owner, сравнение всего normalized runtime digest (исключено только имя загруженного файла и нормализован сам банк), 16 настоящих `learn_batch` updates на seed/arm: 96 actual readout-only writes, ноль физических ticks. После каждого write независимый аудит восстанавливает FP32 W. Свежая native conditional/free evaluation и полный логический post-state совпали побитово у обеих опций. Утверждение относится к этому синтетическому native tiny fixture, не к языковому обобщению.

| Мера (сумма по трём seed) | Dense | Packed |
|---|---:|---:|
| Accounted live owner bytes | 445,356 | 247,776 |
| Source feature tensors retained | 130 | 0 |
| Full native checkpoint file | 21,817,259 | 21,842,839 |

**−44.3645%** accounted live bank bytes; 130/130 source tensor weakrefs released. Все три выбрали byte-plane (246,168 B frame total vs 262,580 raw-layout compressed / 258,294 XOR layout compressed). Кодирование/валидация трёх малых банков суммарно ~1.96 s в concurrent CPU environment, не speedup claim. Full checkpoint **вырос на 0.1172%**: добавление opaque bytes в обычный torch pickle storage не равно сокращению on-disk weight storage. Это отрицательный disk результат, не скрываем его; следующий эксперимент — packed UINT8 storage без pickle expansion, проверка фактических размеров.

Шесть негативных decode контролей (3 corrupt, 3 wrong logical pin), ни один не принят. Raw [gzip JSON](cam_phase40_lossless_native_replay_block_2026-12-28.json.gz) SHA 74a7aa020a62eb33ae2435458470a1960da87cb3b21ddaea3ccc20e7670be59b. Независимая [сверка](cam_phase40_lossless_native_replay_block_audit_2026-12-28.json) SHA ecdacdb1c1a3f29b11427b1dee244efa979f48591e0e19bb3a532b426ff840a8, восстанавливает все raw bytes простым scalar byte plane / XOR inverse, независимые реальные W updates и native decisions.

## Research

- [Compressed Latent Replays for Lightweight Continual Learning on Spiking Neural Networks](https://arxiv.org/abs/2407.03111), ETH Zürich. Их метод временного сжатия допускает потерю точности; здесь иной, строго lossless механизм.
- [Masui et al., compression scheme / Bitshuffle](https://arxiv.org/abs/1503.00638) — обратимые раскладки битов, не переносим их коэффициент сжатия.
- [ECMWF byte shuffle filter](https://sites.ecmwf.int/docs/tensogram/main/encodings/shuffle.html) — FP32 byte planes.
- [Balaji et al., compressed activation replay](https://arxiv.org/abs/2010.02418) — representational drift и replay; lossless storage не исправляет drift.
- [2026 scientific measurement compression benchmark](https://doi.org/10.1002/adco.70015) — отделять layout/block strategy от codec и реального disk/runtime cost.

**G3_tested=false; release_permitted=false.**

Regression: CPU contracts + CAM 3306 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
