# HDC14 — exact vectorized native resident source validation

Preserves all HDC10 canonical byte order, strict source types, complete original/role-bound slots, salience/allocator/geometry, exact resolved HistoricalRow. Only replaces per-episode scalar native modular bind with batched uint16 addition/modulo and equality (refuses overridden native binding). Native code remains unchanged. 2 tests across nonstandard dimensions/widths, mixed slot counts and malformed bool/missing/role/bound/salience/allocator cases. 4 fresh seeds ×3 capacities ×5 interleaved repetitions, 238,080 exact resident-row comparisons with identical SHA/rows/geometry at each repetition. Actual native writes and 16 evictions in each panel; synthetic codes.

| residents | scalar median s | vectorized median s | aggregate speedup | logical x/y code array bytes |
|---:|---:|---:|---:|---:|
|256|.0174|.0103|1.61×|49,152|
|2048|.1932|.1210|1.31×|393,216|
|9600|.6880|.4829|1.50×|1,843,200|

Logical x/y array bytes exclude concat buffers, temporary modular arrays and allocator/RSS. CPU background experiments contribute timing noise; all comparisons exact. Next step qualify full end-to-end window by injecting the same vetted vectorized validator as optional experimental implementation, compare independently opened windows with real lifecycle and resource measurements; do not make current source authority weaker for speed.
