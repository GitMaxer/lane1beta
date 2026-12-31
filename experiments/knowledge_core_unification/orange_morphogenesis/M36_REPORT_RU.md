# M36 — exact compact source-proof interning for prepared read
Base Wave16 6358798, Orange M34 60f27ec (M35 independent).
M34 repeated source receipt strings in detached prepared snapshot, especially orthogonal parent proofs. M36 sorted interned receipt table and exact bitset per bank/alias; union via OR, enumerate low bits to reconstruct original sorted full receipt list. Hex strings are bounded by actual table size rather than JSON decimal integer limit. Immutable plan seal covers table+masks; caller still needs independently trusted current owner/cue/plan pins. No approximate membership or proof digest substitution.

8 fresh CPU panels seed36101/256D,36111/512D × local/orthogonal owner ×96/192 aliases (4/8 banks). Same source and batches for M34, compact and strict read. 5120/5120 full Prediction exact compact/reference (5 repeated batches of128 per panel),1024/1024 stale refusals,96/96 refreshed exact.
|owner|width|aliases|snapshot JSON before→after bytes|compression|compact/prepared speed|
|---|---:|---:|---:|---:|---:|
|local|256|96|423522→317241|1.34×|1.07×|
|local|256|192|816119→664371|1.23×|1.04×|
|orthogonal|256|96|811141→319421|2.54×|1.01×|
|orthogonal|256|192|1591270→671990|2.37×|.97×|
|local|512|96|455923→348965|1.31×|.94×|
|local|512|192|848537→698710|1.21×|1.00×|
|orthogonal|512|96|843537→351733|2.40×|.85×|
|orthogonal|512|192|1623785→704424|2.31×|.95×|

Exact storage improvement, **not universal runtime improvement** over M34 (bitset→receipt list reconstruction may cost); direct strict read speedup99–211×, including both compile steps44–87×. Snapshot bytes logical serialized representation, not process RSS or energy. Optional compact format, not a production replacement. Unit1/1 verifies repeated key union, stale and forged-table refusal. JSON M36_COMPACT_READ_RESULTS.json; run benchmark_compact_prepared_read --assets --out.
