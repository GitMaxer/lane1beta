# N26 — точный metadata union G57 и математический improvement ceiling G58

G57 `9f6018fbe33900b9edf1c0489f563732a82222c6`, G58 `90c7521f`, final bounded pure rows `45cef1c7bdc2d46c89a54c4bd45b8b783a838b7c`. 16 точных файлов SHA256 — N26_SOURCE_PINS.json. Только независимый detached review, без центральных изменений, native ticks, обучения или graph.

## G57: проверка реального числа parse/wire, а не внутренних counters

В actual stock HKB fixture seed23121 5 logical mixed reference/prepared plans: fixed/candidate-fixed/best-first/base-order, raw whitespace aliases в query/region metadata, wrong expected identity в другом плане. Monkeypatch только инструментирует действительные `Query.parse`, `Frame.wire`, `KnowledgeBody.read` и делегирует исходному stock методу. Полный reference batch result **exact ==** prepared_union, включая source evidence, refusals, logical counts, actual order и packet/frame traffic. 48 actual calls /135 logical, 71,985 actual bytes и тот же порядок. Parse 405→105 (ровно 57 distinct raw preflight entries +48 stock read parses, ни одного repeated Receipt.roles); Frame.wire 261→48 (ровно один на actual Frame). Это −74.1% parse invocations, −81.6% wire invocations, не claim CPU throughput. Для нескольких одинаковых вызовов счётчик воспроизводится заново, отсутствует cross-call cache. Same-value source revision изменяет только affected two plans' query proof, следующий batch опять exact равно reference и повторяет текущие actual read/wire work. Неверный later role/time plan отказывается до **любых** Frame/read work (pure parse preflight допустим).

Второй actual fixture seed23141: reverse directional role сохраняет те же pins, но иной typed role и frame SHA; новая scope/time=2 запись остаётся отдельной. Mixed engines 39 actual /52 logical, exact reference/coalesced outputs/order. Canonical alias не переносит чужую anchor/identity authority; foreign/wrong expectation stays local N24. Aggregate input caps N24 intact.

## G58: независимый mathematical bound

Пусть `P` — сумма weighted max squared distance к вершинам simplex только для фактически наблюдавшихся B facets, где Q неизвестна. При известных Q common-query difference равен independent gap. При неизвестной Q и неизвестном B максимум attained при B=Q, т.е. improvement нулевой; при известном B и известном A, подстановка вершины, максимизирующей distance A, даёт difference ≥max(A)-max(B); при неизвестном A максимум `2-min(B)`, improvement ≤max(B). Следовательно independent gap minus exact common-variable upper ≤P. Отдельно проверены outward pad/finite-sum arithmetic; условие `gap>P+4e-8 sum(weights)` не может скрыть strictly dominated rival. Это консервативный сертификат невозможности *улучшить достаточно*, а не proof dominance. Unknown/unread B не добавляет никакой наблюдаемой величины.

Независимое скалярное enumeration (не G58 kernel): 384 scalar all-eight-missing masks ×48 (vertices/ties/centre), 124 multidimensional weighted rows 1/7/24/64 facets, веса 1e-12…1e6. Exact common-variable maxima, independent extrema и потолок из direct vertex enumeration совпадают в пределах FP64 pad; skipped negative не найдено. Near ties и gap≈P boundary не пропускают потенциальный строго выигрышный star; completely unread B=0 potential. Pure row cap256 accepted/257 denied проверен после 45cef1c7. Формального directed rounding/внешней hardware гарантии нет.

## Actual HKB parity и resource tradeoff

Три свежих controlled G54 owners seeds23127/23129/23131, N=12/16/32, equal weights и deliberately strong base weights 8/8 (не learned/held optimization). High cap 65,536, fresh/incremental, reference/prepared: **полная точность source/read/candidate/proof** except computation telemetry. Equal:

| N | actual reads | fresh eval before→after | incremental eval before→after | skipped block terms |
|---|---:|---:|---:|---:|
|12|39|759→198|55→33|561|
|16|51|1395→360|75→45|1035|
|32|99|5859→1488|155→93|4371|

Strong base weighted actual reads17/21/37 (same early-stop winner/source proof), 33/45/93 terms, ceiling skips0. No advantage when real comparison needed. Unread loser revoke leaves conditional separated-with-unread diagnostic unchanged; full scan reports actual `partial_scope` refusal, as N21. All result flags False; no fabricated unread truth.

Value arrays 1,728 B at N12: ceiling unavailable at 1,823; adds exact N×8=96 B at1,824. At 2,052 B where no-ceiling incremental fits (324 B cache), ceiling consumes space and labels fresh fallback. At 2,148 B both fit. This is safe resource fallback, not universally faster. Reported star cap covers retained value/potential/cache arrays only; query-missing masks and weights are additional O(BD), transient arrays/RSS not measured. Work caps0/32/33/66/default tested, no cap excess, any winner exact same full result (otherwise no proof), no false dominance. Public row cap fixed after independent recommendation. No source integrity defect found.

Focused N26 5/5, combined N21/N22/N24/N26 **18/18** at exact final source (`pytest -q .../test_prepared_union_ceiling_review.py .../test_role_batch_review.py .../test_shared_star_review.py .../test_facet_role_review.py`). No native/semantic benefit claimed.
