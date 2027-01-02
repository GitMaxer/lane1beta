# Large cardinality: measured CPU and Python/RSS calibration

**No default change, no speed/ATP generalization.** Frozen public GY25 scratch path (admission module 445aa340…, topology 0d046a17…, tiny dispatch patch 8c5987fc…) and actual pinned HKB core `68e2cecd…`; preceding public 720-row qualification retained. No branch writes. The measurement harness accepts explicit canonical package-root/reference paths so it can be rerun against the eventual exact integration tree. Linux x86_64 cloud, Python 3.12.16; reported AMD EPYC 9V45 processor, 9 logical CPUs available. This is a shared environment, not isolated wall-clock hardware benchmarking.

## Protocol / repeatability

204 deterministic shuffled fresh subprocess jobs, 68 case-arms. Per arm two untraced CPU processes × first dispatch +4 warm repeated dispatches (680 timed queries), and one distinct process for Python tracemalloc peak/retained allocation. GC before each timed dispatch, no result cache, actual current immutable Map and issued binding established before measurement; cold means **first dispatch after import/setup**, not cold disk nor Python interpreter startup. Full menu import CPU and HKB fixture/binding setup CPU separately timed. Linux `ru_maxrss` high-water measured only in untraced processes (baseline after setup, first/warm final), current `/proc` RSS diagnostic. Tracemalloc only Python-tracked allocations during one query; excludes prebuilt input Map/imports and non-Python allocations. Peak high-water growth after setup is not the true per-query RSS peak if import/setup dominated. No timing claims from traced jobs. Python hash randomization is ordinary fresh process behavior, not fixed; outcome and logical ledger identical across all repetitions/measurements.

All 192 ordinary rows (same seeds/actual Map shapes/caps as frozen public qualification) and 12 long-ID jobs exactly reproduce previously frozen certificate/count/status/reason/logical work. No failures/exceptions. CPU process replicate warm-median max/min ratio median1.175, 90th percentile1.626, max1.881, demonstrating substantial measurement variance; no confidence claim from marginal differences. Full menu import median229.25ms CPU (not query time), setup median14.99ms common,22.71ms large. First/warm ratio median1.06 large,1.10 legacy on common certified cases. All numbers rounded, full raw available.

## Same-objective independently certified common cases (128/512 rows)

Twelve cases (two seeds, two sizes, three families: functional-pair and typed-cycle duplicate-heavy, source-rich unique labels), equal total n×10000 work caps. Legacy graph-free and new certify all12; both current strongest view-selected/grouped graph+independent root controls certify11/12; one 512 functional-pair case each uncertified, **excluded from matched timing comparison**. Equal maximum *cardinality objective*, not guaranteed same tied witness IDs or same result metadata shape. Ratios old/new >1 favor new; each case uses median 8 warm CPU readings (two process replicates), peak bytes one trace. Aggregate sums are same-case weighted by time/bytes, alongside median pair ratios.

| Strong control vs new | Matched cert | Logical work sum ratio | Warm CPU sum ratio | Median paired CPU ratio | New faster cases | Python peak sum ratio |
|---|---:|---:|---:|---:|---:|---:|
| Legacy graph-free |12|1.032|1.008|0.891|4/12|1.006|
| View-selected graph+root |11|11.998|1.592|1.675|11/11|1.483|
| Grouped graph+root |11|11.896|1.481|1.564|11/11|1.267|

**Main negative:** against the relevant strongest legacy graph-free control, total warm CPU is almost identical (0.8% aggregate difference), new slower in most individual pairs (median old/new0.891), Python peak effectively equal. New path logical-unit savings do not establish actual CPU improvement over legacy. No default. Against generic pair-graph controls, same certified outcome pairs had lower observed CPU and Python peak, but not the ~12× logical-unit ratio; those generic controls are not the strongest legacy baseline. Cold CPU total old/new1.039 legacy,1.531 view-selected,1.463 grouped; no universal speedup.

Duplicate-heavy vs source-rich, matched sum old/new:

| Control | Duplicate-heavy pairs, warm CPU / Python peak | Source-rich pairs, warm CPU / Python peak |
|---|---|---|
| Legacy |8, 1.190 / 1.000|4, 0.777 / 1.016|
| View-selected |7, 1.623 / 1.418|4, 1.559 / 1.569|
| Grouped |7, 1.600 / 1.327|4, 1.355 / 1.189|

New relative to legacy appears cheaper for duplicate-heavy sum, **worse CPU for source-rich** despite logical work ratio1.061 favorable to new. Sample small and process variance substantial. n128 all six: median new warm2.81ms vs legacy2.21ms; n512 all six: new7.95ms vs legacy9.53ms; do not infer monotonic advantage or global selection from these descriptive medians. At n128 median Python peak187.5KiB new,187.3KiB legacy; at n512 683.9/683.7KiB. Generic peak ratios reflect additional graph/evidence construction/return, not hidden allocation outside query. Common new/legacy median baseline RSS high-water ~27,648KiB; median cold growth0 at128,384KiB at512. Some queries allocate but do not exceed baseline import high-water.

## Large public-reachable cases (new only, legacy unsupported)

Same two seeds and three families, direct ≤8 typed seeds≤16 roles, n×300 declared cap. All 12 independently exact. Absolute CPU/bytes only; no speed ratio to refusing legacy/generic controls.

| Rows | Certified | Warm median CPU (range) | Cold median CPU | Python query peak median (range) | RSS baseline / final high-water median |
|---|---:|---|---:|---|---|
|1024|6/6|13.80ms (11.39–15.76)|15.74ms|1.244MiB (1.242–1.551)|27,776 / 28,949KiB|
|4096|6/6|66.35ms (49.40–84.26)|66.15ms|4.236MiB (4.229–4.519)|29,455 / 34,030KiB|

Observed 4096 source-rich median80.84ms, duplicate-heavy functional pair52.46ms, typed cycle66.83ms. No bound on runtime from these medians, no claim of actual authored requirement >512. High-water includes setup/imports and repeated dispatch; cannot be interpreted as exact allocation per query. Current/direct query result digest included.

Low-budget source-rich refusal (n×100, independently incomplete audit, no result): 1024 0/2 exact, warm median13.47ms (11.08–15.86), Python peak0.995MiB; 4096 0/2, warm41.78ms (41.57–41.99), Python peak3.721MiB. Refusal still incurs substantial actual verification/search/partial audit work; not equivalent output. No speed ratio to successful query.

## Scalar unit calibration and long-ID adversary

Spearman rank correlations on certified common cases (descriptive; n12 or n11): new work→warm CPU rho0.902, work→Python peak0.937; legacy0.685/0.937; view-selected0.891/0.955; grouped0.864/0.927. Row-size confounds much of relationship: within n128 and n512, new CPU rho0.600/0.600 (n6 each), legacy0.086/−0.657, grouped0.657/0.100 (n6/n5). Unit schedule measures discrete declared work, not calibrated cycles/bytes/energy; no causal conversion or predictive latency guarantee.

Long-ID test same n128 source-rich fixture and exact logical outcome; prefix consistently applied to every actual identifier, role, type, scope/source, owner (not truncated). New scalar work **21,727 unchanged**. Legacy **23,091 unchanged**.

| Common prefix length | New warm CPU | New Python peak | Legacy warm CPU | Legacy Python peak |
|---:|---:|---:|---:|---:|
|0|3.52ms|225KiB|2.31ms|234KiB|
|1024|5.00ms|2,022KiB|6.22ms|2,031KiB|
|8192|22.96ms|14,762KiB|22.31ms|14,771KiB|

At prefix8192 new traced query peak ~65.5× original; same logical units, observed CPU ~6.5× (measurement noise notwithstanding). New RSS high-water baseline/final ~46,070/48,022KiB vs short ~27,648/27,648. This also illustrates why high-water delta is not query allocation size (setup can set high peak). HKB accepts arbitrarily long nonempty strings, no byte cap. Large query row/work cap must **not** be advertised as denial-of-service, elapsed-time, or memory-byte guarantee. Any future byte admission policy should be ecosystem-wide and explicitly metered; no schema or runtime changes here.

## Reproduction files

`LARGE_CARDINALITY_CPU_PROTOCOL.md`, `benchmark_cardinality_cpu.py`, `verify_cardinality_cpu.py`, `summarize_cardinality_cpu.py`, `LARGE_CARDINALITY_CPU_RAW.json`, `LARGE_CARDINALITY_CPU_SUMMARY.json`, report. Invoke benchmark with `--package-root <canonical root containing experiments/> --reference <pinned HKB core.py> --output <raw.json>`, verifier with `--raw <raw.json> --qualification <prior public admission benchmark.json>`, summarizer with `--raw <raw.json> --output <summary.json>`. Exact logical parity reproducible; physical timings naturally variable. No branch changes and no performance-based default conversion.
