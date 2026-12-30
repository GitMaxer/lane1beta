# HDC45 — exact one-pass native TDR compiler and faster strict source digest

Two fresh actual full BPE encoders, 100,514 complete token rows, all inverted postings and normalized 64D cortical vectors **bit-identical** to stock native `TokenCandidateIndex`; 128 full candidate reports exact across actual queries. Direct compiler computes only actual source token bins once, uses sorted unique indices and original float reduction. Complete typed source schema, canonical map JSON and tensor SHA, source method/file pins, exact packed-data SHA before/after. Tests mutate base bins, projection, module offsets, micro weights, hash primes, hash window and every BPE map; both old/new source digest detect all; extra field refused; corruption of packed CSR refused. Quiescent owner contract only, not concurrent ABA prevention.

| Seed | Native index build | Direct compact build | Prior pin median | Fast pin median | Old 32q | New 32q (validation+score) |
|---|---:|---:|---:|---:|---:|---:|
|9261|68.61s|33.82s|.984s|.395s|1.341/1.242s|1.363/1.231s|
|9263|69.13s|51.31s|1.802s|.839s|3.247/2.131s|2.091/2.097s|

Old structure87.29/87.32MB estimated, packed8.250MB, unchanged VSA12.866MB (no common token mapping included). No blanket speed claim (shared host and exact source hash cost); direct build improves ~2.03×/1.35× and one-pass enables SLL initial columns HDC46. Query timings roughly parity or better at full vocab large window, but not single-query runtime. For genuine live integration, existing owner source/epoch lifecycle must enforce exact current state; review before changing production.
