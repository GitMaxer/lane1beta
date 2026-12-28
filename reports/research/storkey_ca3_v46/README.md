# V46 — incremental Storkey local-field CA3 anti-interference

02:08 UTC, source [Storkey ICANN 1997](https://homepages.inf.ed.ac.uk/amos/publications/Storkey1997IncreasingtheCapacityoftheHopfieldNetworkwithoutSacrificingFunctionality.pdf),
[correlated sequences](https://www.research.ed.ac.uk/en/publications/hopfield-learning-rule-with-high-capacity-storage-of-time-correla/),
[basins of attraction](https://www.research.ed.ac.uk/en/publications/the-basins-of-attraction-of-a-new-hopfield-learning-rule/).
Biological context [Nature Neuroscience 2025 memory specificity](https://www.nature.com/articles/s41593-025-02014-0);
Storkey is computational, not claimed biological CA3 rule.
For bipolar actual native observed pattern x, symmetric old W,
local field h=W x, correction
ΔW=(x xᵀ - x hᵀ - h xᵀ + 2W)/N, zero diagonal, same native
[-1,1] bounds. Apply decay first when native capacity threshold
requires. No pattern archive, extra persistent learned state or
modified default native dynamics. FP32 CPU, native N64 and
capacity8. Exact strength-zero reconstruction of native Hebb
baseline at every write; independent explicit pair-equation test.

8 source streams (4 seeds×2 regimes), **256 actual native
Hippocampus local physical ticks** from independent Gaussian EC
and correlated EC prototype streams. Source actual DG and
pre-completion CA3 using native projection/ACh. For each of
four matched detached owners, actual native ca3_store/reset
(no sequence or association), then candidate arms overwrite
only CA3 auto matrix at same write boundary. 1024 native writer
calls incl 768 candidate replacement writes; 288 actual batched
native ca3_retrieve calls, no physical ticks for direct retrieval
seams. Query is exact observed bipolar CA3 or matched 8/16 bit
flips (not unseen language); old and recent measured separately.

Exact recall counts:
| regime | writes | flip bits | native | Storkey matched decay | Hebb no decay | Storkey no decay |
|---|---:|---:|---:|---:|---:|---:|
|independent|8|8|6/32|32/32|6/32|32/32|
|correlated|8|8|14/32|25/32|14/32|25/32|
|independent|16|8|4/64|13/64|3/64|43/64|
|correlated|16|8|11/64|15/64|10/64|44/64|
|independent|32|8|9/128|20/128|8/128|28/128|
|correlated|32|8|9/128|16/128|16/128|28/128|
|independent|32|16|8/128|17/128|5/128|9/128|
|correlated|32|16|8/128|15/128|14/128|15/128|

At32/8-bit native mean bit accuracy .677/.665; matched decay
Storkey .664/.642 (despite more exact), no-decay Storkey
.784/.760. Old half exact no-decay Storkey8/64 and14/64 vs
native3/64 and2/64; still substantial forgetting. No-decay
after high load may saturate; not acceptable until tested
actual public native stream, larger load, recency and false
recognition. No whole organism language or general capacity claim.
Two focused tests passed. Next V47 test observed public native
CA3 patterns under larger load, slow decay sham vs no decay,
unstored cue false recognition.
