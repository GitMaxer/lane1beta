# HDC10 — read-only current native source window

HDC05 historical bitmap is not native provenance. `NativeDHTWindow` validates exact owner object and thread, native geometry, original-code inventory, salience/allocator, and role-bound equality at construction and before/after each bounded query window. Exact raw ranking + receipt SHA, no live execution permission. Quiescent single-thread contract only, not concurrent ABA detection, no graph/LSH equivalence. Actual stores, eviction and corrupt/foreign/thread-invalid cases covered by unit tests. Both original shared-open timing and rerun separate scan-only-open timing preserved; no changed queries or seeds.

24 actual native DHT instances with controlled synthetic resident addresses, four seeds × three N × two distributions. Each panel 8+32+128 queries = 4032 exact matching ranking receipts across separate bitmap and scan windows, 24/24 stale refusals after real write/eviction. This is native algorithm/source lifecycle evidence, not actual semantic episode distribution. CPU ratio below includes separately measured construction and both full current source validations; identical result scope.

| N/distribution | median open bitmap/scan s | 8 q end-to-end | 32 q | 128 q |
|---|---:|---:|---:|---:|
|256 IID|.022/.017|1.09×|1.46×|2.87×|
|256 clustered|.021/.015|0.91×|1.24×|1.72×|
|2048 IID|.141/.119|1.27×|1.65×|3.40×|
|2048 clustered|.158/.118|1.03×|1.72×|2.21×|
|9600 IID|.761/.552|1.23×|1.54×|2.77×|
|9600 clustered|.798/.659|1.05×|1.13×|1.70×|

The full validation dominates short windows (e.g. 93.2% IID at N9600 Q8), and some timings vary with background native research. At 128 queries the strict gate can remain substantially worthwhile. Exact source registry checks are not a bottleneck to remove by weakening identity; HDC14 tests faster exact validation. Need actual physiological resident rows, owner lifecycle/concurrency and memory/resource gates before runtime integration. No native production switch.
