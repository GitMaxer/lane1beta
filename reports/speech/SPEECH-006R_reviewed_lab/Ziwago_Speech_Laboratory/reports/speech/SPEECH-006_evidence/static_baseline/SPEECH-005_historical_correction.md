# SPEECH-005 historical metric correction

Recomputed offline from both accepted raw candidate JSON files; no new model job.

The correct denominator per arm is **20 content targets** (8 train + 12 held-out), not 24. There are 8 EOS targets per arm. Unconditional top-1 treats every eventless target as incorrect; conditional NLL uses only common scored positions.

| Arm | Content scored / total | EOS scored / total | Unconditional content top-1 |
|---|---:|---:|---:|
| A | 8 / 20 | 0 / 8 | 0.000 (0/20) |
| B | 8 / 20 | 0 / 8 | 0.000 (0/20) |
| C | 0 / 20 | 0 / 8 | 0.000 (0/20) |
| D | 0 / 20 | 0 / 8 | 0.000 (0/20) |
| E | 0 / 20 | 0 / 8 | 0.000 (0/20) |

## A → B common-scored NLL

| Split | n | A mean NLL | B mean NLL | B−A |
|---|---:|---:|---:|---:|
| Train | 4 | 2.8328955 | 2.4462812 | -0.3866143 |
| Held-out | 4 | 2.8325090 | 2.4691074 | -0.3634015 |
| Pooled | 8 | 2.8327022 | 2.4576943 | -0.3750079 |

Top-1 is 0/8 on paired scored support in both A and B. Eventless NLL remains null. This correction changes only the historical accounting; it does not rerun or alter SPEECH-005.
