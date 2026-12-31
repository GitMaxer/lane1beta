# Y317 — exact batched historical physical archive decode (two native owners)

No new physical simulation. Same Y311 compressed bytes, native physical records, all outer and reconstructed raw/source/ACh digest checks, no changed archive format. Batch requests compile graph once, preserve exact per-row FP32 ordered scatter, and group equal tick lengths in bounded chunks (32 rows or lower). Raw fallback remains exact; long single physical recurrence records use the original scalar decoder. Malformed, stale, and corrupted members refuse the whole request. Unit mixed lengths/raw fallback and rehashed corrupt inner digest checks pass.

| Physically observed owner | actual records / ticks | raw FP32 coords | scalar Y311 compressed | exact batched compressed | scalar raw-only | same batched raw-only |
|---|---:|---:|---:|---:|---:|---:|
| 22001 | 152 / 4,256 | 544,768 | .16918 s | .02787 s | .03437 s | .01846 s |
| 22003 | 152 / 4,256 | 544,768 | .18167 s | .02670 s | .03523 s | .02049 s |

Median five rotating-order repetitions of full decoded request with all validation, exact checks outside timing. Two fixed actual owners: **6.07× / 6.80× faster vs scalar Y311 compressed decode**, 1.23× / 1.32× vs scalar raw-only. Stronger raw-only **batch** remains 1.51× / 1.30× faster than compressed batch, but does not have Y311's ~76.6% complete archive saving. Correctness: 1,089,536/1,089,536 raw FP32 coordinates bitwise across two owners plus all per-cell source maps and FP64 ACh, every repetition; twelve corrupt/stale request cases refused. Both pass fixed local gate; third fixed owner pending. No native runtime, future prediction, or system-wide acceleration claim. [Actual receipts and timings](two_owners.json); [protocol](PROTOCOL.md).

## Third independent owner: complete fixed qualification 3/3
22007: 152 records/4,256 native ticks; same exact compressed archive; 544,768 FP32 raw coordinates bitwise plus all source maps and ACh. Median full batch .0286354s vs scalar compressed .2018808s (**7.05×**), scalar raw .0361647s, stronger batch raw .0201811s. Six additional corrupt/stale request cases refused. Aggregate 456 physical records/12,768 actual ticks and 1,634,304/1,634,304 bitwise coordinates per comparison; 18/18 atomic invalid requests refused. All three pass fixed local >=1.5× criterion. Same unchanged Y311 archive saving 76.63%. Qualifies optional historical archive decode; not an active native runtime hook. [Third receipt](seed22007.json).
