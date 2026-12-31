# P254 — Compact vocabulary append: exact but not enough end-to-end speed
Actual two fresh CPU owners, 128 physical ticks and 32 actual local updates before append measurements. Legal official GPT-2 BPE IDs, old 8,192/16,384, added 32/256/1024, full high-level guarded transaction, exact old W and full export parity, complete rollback 4/4. Both candidates held full transaction/equivalent digests at all 12 conditions; no registration physical ticks. Speed vs current authorized wrapper (AB/BA two repetitions):

| owner | old size | +32 | +256 | +1024 |
|---|---:|---:|---:|---:|
|11909|8192|1.434×|0.949×|1.130×|
|11909|16384|1.117×|1.040×|1.130×|
|11923|8192|1.046×|0.997×|0.922×|
|11923|16384|1.359×|1.073×|1.148×|

**NO-GO** preregistered >=1.2× both owners with no regression. Compact token→W construction is exactly feasible, but total transactional work remains dominant and speed regression occurs. Keep current authorized wrapper; optimize the transactional boundaries only with exact rollback and actual process measurements. No live runtime/default changes.
