# Independent matched-debit aggregate receipts

Full public synthetic raw runs are large (6.5MB and30MB uncompressed);
not copied wholesale into the source repository. Raw first SHA
c661728c804906188fda34ebd2df46ca7cc4e3eaf92cb20cd0de6160b47c0e12;
raw second SHA b8a144a3d5db870d971e38c0b1f529c20bfb9bd33c7fc28baeb591c19b6c2862.
`verify_zano_matched.py RAW.json[.gz]` independently recomputes exact
represented L1, cost, stored payer debit, per-zone sum/limits and paired
mode equalities using rational arithmetic; verifies all summary metrics.
See verified aggregates (576/1728 visits; 6336/27648 total arm episodes).
History margin wins 36/36 vs native-last: strong synthetic control with
identical realized drift and disposable debit. Adaptive superiority not
established; no activation.
