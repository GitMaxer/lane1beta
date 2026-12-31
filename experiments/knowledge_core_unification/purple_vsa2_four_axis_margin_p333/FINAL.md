# P333 — sixteen output labels: actual full-vocab PA structured margin gains within same physical owner
1597 actual CPU ticks, same prequalified owner12047 and actual captured 32 onset+32 continuation receipts, four physical content axes and independent source presence axis. Frozen base W/Theta, matched feature size32, zero initial A, equal norm96 budget. PA uses actual full-vocab rival and teacher only in fit; free generation no masking or forced EOS.
| Arm | Fit free (32) | Held free (32) | Old exact | Unsupported local adapter | Unsupported actual output |
|---|---:|---:|---:|---:|---:|
| Base |0|0|6/6|0/6|1/6|
| CE structured |4|5|6/6|0/6|1/6|
| PA dense |32|15|6/6|0/6|1/6|
| PA structured |32|28|6/6|0/6|1/6|
| PA swapped physical role features |4|3|6/6|0/6|1/6|
Actual capture margin at least1: PA structured64/64, dense34/64; CE32/64, top1 36/64. PA norm18.32 vs dense20.52, CE16.72; wider CE cap not binding (same learned pin as P327 structured). This is a true physical 16-label replay improvement, not continuous online learning of 16 labels. Four structured held errors are early natural EOS on cold reordered prompts, not forced output. Base already emits one unsupported response with no adapter, so full epistemic gate remains false. Fresh template/margin4 P339 separately validates transfer. No active runtime/default change.
