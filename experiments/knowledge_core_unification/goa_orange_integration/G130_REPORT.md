# G130 — exact call-local witness cache + conditional 37-byte replay receipt

288 matched WISDM HELD controlled-mask cases, same G129 inputs and cadence. Uncached and cached outputs (including full canonical witness bytes/hash, score intervals, exact prefix and rounds) match exactly apart from named cache counters. All 264 constructive receipts (69+72+57+66) independently reconstruct the same exact witness from the receiver's identical paid model/calibration/candidate inventory and known prefix. Receipt is 37 B; not a standalone self-contained proof. Missing source is still hypothetical, not authenticated truth or native execution.

| Mask | cap | proofs | mean bound calls uncached→cached | mean extrema calls uncached→cached | median sender ms uncached→cached | median replay ms | mean final prefix + receipt B |
|---|---:|---:|---:|---:|---:|---:|---:|
| one candidate wholly absent |4|69/72|33.74→19.07|17→6|409.47→242.30|92.41|172.65|
| one candidate wholly absent |8|72/72|34.40→19.68|17.33→6|410.75→258.44|100.78|174.79|
| every candidate one facet absent |4|57/72|48.29→35.36|48.29→1|749.78→538.25|106.18|191.36|
| every candidate one facet absent |8|66/72|55.40→42.47|55.40→1|752.91→566.52|118.65|204.25|

Sender median paired speedup 1.74×, 1.86×, 1.33×, 1.39×. Include successful assembly (median .44–.50 ms) and receiver replay: median total 348.25, 360.90, 648.05, 738.89 ms. No blanket latency win over unguarded G129. Conditional prefix+receipt versus G129 no-guard prefix179/250/182/253 B: cap4 one-candidate saves only 3.4%, cap8 saves 30.1%; cap4 all-candidate loses 4.9%, cap8 saves 19.3%. The 13–15 kB canonical proof still exists locally; full standalone transport remains larger. Paid shared model/prefix availability is required; independent replay overhead is real. Conservative exact bound cache is call-local, no source frames, default off. Receiver rejects tampered candidate order/identity, input, calibration or prefix and recomputes proof, not a trusted digest-only acceptance. No source owner read, graph or native result.
