# M293 — actual scaled source-density stress for HDC residual cache

M290 logical cache break-even predicted335 FIT sequences for bundle128 INT8+16 residual. Stress actual all available FIT observations in three actor splits chosen by count (two near335, one below), CAL capped3/actor. Initial attempt registered five transitions per sequence and **correctly refused existing Atlas 8 MiB history allocation cap**; did not alter cap. Rerun registers only the three actual horizon packets needed by this associative memory task, omitting unused adjacent transition packets and no model training from incomplete transitions. Explicit <=256 source revision batches. Actual source receipts903/1101/1122, FIT sequences267/336/342.

| Panel | raw INT8 forecast MSE / bytes | bundle128+16 MSE / bytes |
|---|---:|---:|
|293121|.048335 /50196|.050266 /52616|
|293131|.046092 /63168|.045002 /63104|
|293141|.048348 /64296|.048463 /64016|

Shared learned basis included; 336/342 records reach theoretical break-even, logical savings only64/280B; one actual panel ~2.36% better forecast, another essentially equal/slightly worse; smaller panel marked tradeoff. Pure bundle128 smaller but generally higher error. No robust material total-space advantage; raw INT8 remains the simpler recommended cache. Real storage includes metadata and original source receipts kept separately; no lossless or native performance claim. The actual history cap preserved. [KIT](https://doi.org/10.1089/big.2016.0028).
