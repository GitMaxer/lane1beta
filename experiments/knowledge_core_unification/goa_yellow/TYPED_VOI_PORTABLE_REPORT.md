# GY33 exact import portability correction (no policy or semantic change)

Root integration discovered a real package import defect: original exact frozen hard-zero module imported top-level ShadowSuggestion, while typed adapter imported package-relative ShadowSuggestion. With package directory also on sys.path, both Python classes exist; strict type guard correctly refused different-class output. Without package directory on sys.path, historical top-level-only import could be unavailable. No weakening of exact class validation or global alias mutation.

Fix: preserve historical frozen hard-zero source SHA67786672405c5a7979165f1f1d234dbf62f2f87731945870bc65d8606db9063f and exact policy table SHA13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b unchanged; versioned import-only portable copy relative-first/top-level fallback; length guard portable wrapper same historical behavior; typed adapter only changes two import lines to portable guard. Nonimport AST exact equal both original/portable filter and old/new typed advisor. No fee/cap, source authority, feature, table, selector, output or model change.

Source pins:
- typed_voi_advisory.py d0cc7600cc740428882eca9304ad9ec62a7288a60332c83a4a11a1bfb9867596 (original exact source SHA53bc4757d837be6e3b87c16adfbdc6c4d4922dd11e99a242130d290f981e5193 preserved in gzip301cf48b0cba17159a9f8f61468068e8a22f8f2995e104aa804c2306161bcb63).
- frozen_voi_zero_filter_shadow_portable.py 3a83c369c5ab59f2b51cf685a1321268118a34b590448ba16768cb7ab6f0158b.
- frozen_voi_zero_filter_shadow_guard_portable.py bb4d5d0604c42e5e7a2969decd1b80ba75afa3179e232cc91ef0114aaff33cc5.
- test_typed_voi_portable_import.py 5a3928ac9918cec9ac74909564180b010d1ca677b67ff63b926a63d7525b6cd9.
- Minimal contextual patch TYPED_VOI_PORTABLE_GY33.patch daa2b0c1f8a3818db02e449adf4fa491e75a61456a439f8e64e23cf024df6b72, apply-check against exact original package passes.

Actual pinned core tests in three fresh contexts: standalone11 pass/1 mixed-only skip, isolated package11 pass/1 mixed-only skip (verified no top-level frozen_voi_shadow on sys.path), mixed package with package directory present12/12. Explicit canonical class identity check, forged exact-field different-class output refused, actual top-level foreign class in mixed package context refused. No arbitrary type relaxation. Independent native audit additionally isolated package10/10 and standalone15/15, 3196 outputs exact parity each context, corrupted/foreign subclass/actual cross-import duplicate class refusals.

**Full actual current parity reruns both contexts** same frozen 133-world archived/targeted/fresh protocol,266 modes/64 cap attempts, no provider reveal: standalone portable raw JSON exactly identical to prior frozen original except new typed source hash. Actual package-context raw JSON exactly identical to standalone portable except benchmark source hash (package variant only module import lines). All decisions, aggregate parity checks, caps, exact work and independent demand counts unchanged.
- standalone portable raw gzip fe54ef4987eca5df74b31be1dcc505084106d5822a245573404e4cd29253dd3a (decompressed06e99e9e1e2439affdf12c5fdc73f75ef8f97d1110c61250bbf05dea1ecdc9a3), same benchmark original527f1aec….
- package variant benchmark_typed_voi_advisory_package.py 9e11b4634a98e9b89598ebc2448d3b4e57092d0b40427c12ca684d3a7f5b7ef8; raw gzip d561e2047f5390f650c83087b0f119e84278ca9e665b5cc8eea1286db13d2088 (decompressed98172c48df3349b6cc282a85fd91f5570e481d0e15ac9b16540d4f9fabd6dd13).

Keep original policy, filter, guard and original raw archive exact. Copy versioned new modules and minimal adapter import change. No new empirical learning, no default runtime/production/native/source/HKB authority; existing GY33 detached typed advisory boundaries identical.
