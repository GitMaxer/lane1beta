# HDC84 — exact streaming binary DHT state pin

16 detached actual native DHT objects, four fixed seeds at each capacity; repeated full-state scans. New binary version is not numerically the same SHA as JSON; it preserves typed valid-state distinctions and ordered native field semantics. Both scan complete graph/addresses/clock. No cached scan or runtime owner substitution.

| Residents | Median JSON ms | Median binary ms | Median paired CPU speedup | Range | Median Python traced peak ratio |
|---:|---:|---:|---:|---:|---:|
|128|69.49|15.26|4.65×|4.50–4.72×|23.01×|
|512|612.43|103.29|6.13×|3.53–11.01×|24.80×|
|4096|5659.18|667.98|8.10×|2.68–17.97×|25.31×|
|9600|15827.29|2315.96|6.88×|5.37–14.33×|27.58×|

Synthetic address/concept inputs on the real disposable native class. Timing variability retained (parallel owner load); peak is Python tracemalloc only, not RSS. Distinct versioned archive pin requires one explicit migration/requalification, not equality to old JSON hash. HDC85 will test whether this actually reduces full source-current detached transactions, retaining all validations and exact sidecar parity.
