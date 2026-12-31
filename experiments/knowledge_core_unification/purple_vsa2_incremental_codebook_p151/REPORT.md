# P151 — Packed codebook reuse across evidence revisions: qualified prototype

Independent fresh actual BPE fixtures; full packed bytes, labels, code and page pins, full integer score vectors and status parity across conflict, revocation, support loss, restoration and append. Reuse is deterministic sign-code reuse only, never factual result cache. Stale reads refused.

| Seed | Operation | Rows reused | Added/removed | Same bytes object | Stock ms | Reuse ms | Ratio |
|---|---|---:|---:|---|---:|---:|---:|
|10609|conflict|195|1/0|False|7.276|0.389|18.71×|
|10609|revoke-conflict|195|0/1|False|7.897|0.303|26.10×|
|10609|conflict|195|1/0|False|7.995|0.428|18.68×|
|10609|revoke-conflict|195|0/1|False|8.212|0.300|27.37×|
|10609|conflict|195|1/0|False|4.778|0.261|18.34×|
|10609|revoke-conflict|195|0/1|False|6.788|0.220|30.81×|
|10609|withdraw-support|195|0/0|True|5.158|0.134|38.44×|
|10609|restore-support|195|0/0|True|4.899|0.123|39.93×|
|10609|append|195|2/0|False|5.059|0.283|17.86×|
|10609|append|197|0/0|True|5.317|0.127|41.73×|
|10613|conflict|195|1/0|False|7.955|0.378|21.02×|
|10613|revoke-conflict|195|0/1|False|7.950|0.312|25.47×|
|10613|conflict|195|1/0|False|7.746|0.383|20.23×|
|10613|revoke-conflict|195|0/1|False|6.097|0.218|28.01×|
|10613|conflict|195|1/0|False|4.707|0.220|21.38×|
|10613|revoke-conflict|195|0/1|False|7.346|0.325|22.59×|
|10613|withdraw-support|195|0/0|True|7.596|0.183|41.62×|
|10613|restore-support|195|0/0|True|6.534|0.176|37.18×|
|10613|append|195|2/0|False|4.958|0.246|20.17×|
|10613|append|197|0/0|True|5.095|0.134|38.15×|

Exact raw score comparisons: 415,292. Both local refresh gates pass. Cold compile comparators separately recorded; no claim that initial creation is accelerated. Revisions still update global pin, all scores are computed from current numeric page bytes. No neural ticks/runtime default.
