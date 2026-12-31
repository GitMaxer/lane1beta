# M300 — incremental sufficient statistics для независимых наблюдений

Обновление Gram G, cross R и residual covariance S с помощью rank-one, одна новая подлинная independent FIT group за раз; все прежние FIT/CAL source receipts повторно проверяются, stale/foreign/repeated actor и revoked source отказываются. При повторном actor требуется rebuild, поскольку меняется group balance. CAL тот же набор rank/ridge. Eig вместо SVD — разные арифметические пути, не bit-exact cache. 3 актуальных source панели KIT, 36 sequential new group additions.

- 786 780 координат recursive horizon1–3 сверены с полным refit, максимальная абсолютная разница 1.44e-14; 36/36 выбранные rank/ridge совпадают. 36/36 stale read и 3/3 revoked source update refused. Unit foreign/repeated/CAL/source guards.
- Mean update 2.327 s, full rebuild 2.482 s (~1.067×; по панелям 1.055–1.078×), source publication исключено одинаково, source digest/validation оставлены. Незначительная выгода при доминирующем integrity cost. Numeric memory stats + weights + CAL arrays 138–150 KB против full derived W 18 KB, около 8× (без источников, одинаковых для обеих). Не оправдывает постоянно хранимую статистику при таком масштабе.

Сохраняется как opt-in detached research, не заменять GroupedDerivedField и не переиспользовать как bit-exact source receipt. [KIT](https://doi.org/10.1089/big.2016.0028).
