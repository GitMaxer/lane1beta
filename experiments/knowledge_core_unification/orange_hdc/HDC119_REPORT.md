# HDC119 — stateless balanced pair positions, explicit scalar revision

Feistel cycle-walk deterministic bijection on bounded D, no stored coordinate order, non-cryptographic, not independently authenticated. Four seeds ×D64/516/4096×Q64/256, 24 panels ×512 observed synthetic level transitions =12288 **each method**, exact packed update vs independent full re-encode. Initial lighter metadata preaudit retained separately; strengthened digest binds full code config, level, monotonic revision, bytes; stale previous pin even same packed code/revision refused, external packed corruption and foreign code config rejected. Exact level slope/balance unaffected; current state algorithm remains detached.

| D | Stored order bytes | Stateless params | Stored cold encode ms / incremental ms | Stateless cold encode ms / incremental ms |
|---:|---:|---:|---:|---:|
|64|320|72|.006 / .011|.090 / .090|
|516|2580|72|.007 / .014|1.001 / .256|
|4096|20480|72|.014 / .030|.256 / .103|

Stateless memory reduction up to~284× for generator metadata, but slower CPU, especially non-power-of-four domain516 cycle walking. Cross-seed mean abs at D516 stored .0355 vs stateless .0352; max .1783 vs .1938; D4096 mean .0126 vs .0125, max .0576 vs .0654. No cryptographic or universal collision-free claim. Use stateless only when persistent codebook footprint matters more than runtime; direct scalar still far smaller. HDC120 actual physical scalar-role event-bundle tests end-to-end.
