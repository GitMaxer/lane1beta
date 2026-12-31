# P150 — Immutable sealed page refresh: qualified prototype

Fresh actual input fixtures, 144 keys and 18 pages. Compare full current Stable.compile with immutable refresh; exact global pins, numerical page blobs, labels, layout and scalar result parity after every transition. Retired source receipts kept in global memory, unchanged numerical pages share identity; no answer cache.

| Seed | Operation | Identical objects reused (prior pages) | Stock ms | Refresh ms | Ratio |
|---|---|---:|---:|---:|---:|
|10603|conflict|17/18|20.158|1.670|12.07×|
|10603|revoke-conflict|17/18|20.085|1.757|11.43×|
|10603|conflict|17/18|20.123|1.576|12.77×|
|10603|revoke-conflict|17/18|20.053|1.808|11.09×|
|10603|conflict|17/18|20.270|1.653|12.26×|
|10603|revoke-conflict|17/18|16.008|1.336|11.98×|
|10603|withdraw-support|17/18|29.943|1.926|15.55×|
|10603|restore-support|17/18|17.482|1.421|12.30×|
|10603|append|18/18|20.691|0.696|29.72×|
|10603|append|18/19|13.597|0.671|20.27×|
|10603|bulk-revoke|0/19|25.162|26.533|0.95×|
|10607|conflict|17/18|19.451|1.595|12.20×|
|10607|revoke-conflict|17/18|13.063|1.122|11.64×|
|10607|conflict|17/18|13.465|1.027|13.11×|
|10607|revoke-conflict|17/18|26.583|2.194|12.12×|
|10607|conflict|17/18|13.771|1.171|11.76×|
|10607|revoke-conflict|17/18|14.639|1.197|12.22×|
|10607|withdraw-support|17/18|12.722|1.019|12.48×|
|10607|restore-support|17/18|13.606|1.185|11.48×|
|10607|append|18/18|15.993|0.618|25.89×|
|10607|append|18/19|16.504|0.696|23.70×|
|10607|bulk-revoke|0/19|12.234|11.455|1.07×|

Both local-edit gates pass; 17/18 old pages survive by object identity on local conflict and support edits, 18/18 on first append. Full bulk revoke touches all 19 pages and falls back to near parity with full reconstruction; no universal speedup claim. Initial local-only run also retained. No physical ticks, no default activation.
