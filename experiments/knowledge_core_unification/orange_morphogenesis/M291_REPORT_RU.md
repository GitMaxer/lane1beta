# M291 — exact source-qualified temporal batch forecast

`read_many` keeps same per-vector arithmetic, immutable owner snapshot at every source step, bounded batch of at most8192 queries and16384 accumulated steps. Owner digest checked at batch boundaries, no FP matrix reassociation. Original scalar read semantics maintained (one final digest check); initial timing trial inadvertently also added scalar pre-digest and was discarded, corrected experiment rerun. Three actual HKB sequence panels with 630/620/635 receipts and 100/93/54 held queries each horizon3. 34827/34827 exact coordinate and 2223/2223 hash identity,9/9 foreign/stale/revoked batch refusals.

| Panel | scalar wall seconds | batch wall seconds | speedup |
|---|---:|---:|---:|
|291101|.225210|.009024|24.96×|
|291111|.208467|.010489|19.87×|
|291121|.124333|.007721|16.10×|

Detached CPU prediction component with exact current receipt contract; not whole organism acceleration, power or native semantic output. Focused exact scalar-vs-batch replay/empty request/foreign/stale tests1/1 plus temporal uncertainty regression. [KIT](https://doi.org/10.1089/big.2016.0028).
