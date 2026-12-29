# Position-specific W credit — native intervention, guard vs matched sham
**Mechanism verified; behavioral candidate rejected for promotion.** The actual continuation projector write is a reproducible source of relative identity interference. Bounded same-norm protection neutralizes that write's adverse fixed-anchor contrast and improves every tested live role contrast relative to both controls, without improving complete answers. It also loses the one retained literal answer. This is a useful localization and an engineering constraint, not a language-quality fix.

## Protocol
[Stock localization](STOCK.md), [fixed plan](PLAN.md) and [phase selection](selection.json). Prior exposed seeds302,304; unchanged native source pin 4aa429014f4a06ddc96b5140081389e98d477b6b, source hash 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71. Native acquisition, pre-state, owner bank exactly replayed for all six arms; stock exact full post-state and training receipts. The sole candidate change is the native local SLL projector update direction, after common prior span/frequency credit: on selected continuation writes only, if the actual fixed training-form contrast is predicted to decrease for either tracked rival, remove the component parallel to that contrast and restore L2 norm. Trust requires cosine≥0.5 and current training read's credit dot≥50%. Sham rotates by the same angle and preserves same norm in an independent direction, with same local trust and trigger. No inference-time changes or answer injection, no heldout reference used for selection/protection.
 
## Actual writes
|metric|stock|guard|angle/norm sham|
|---|---:|---:|---:|
|physical role W writes (both seeds)|56|56|56|
|continuation direction changes|0|24/24|24/24|
|actual full W cumulative update norm, both seeds|14.926892|14.933365|14.944130|
|302 continuation quiet contrast net|−0.371542|−1.15e−7|−0.354176|
|304 continuation quiet contrast net|−0.471520|−7.19e−8|−0.415778|
|302 continuation path contrast net|−0.839923|−1.87e−8|−0.812059|
|304 continuation path contrast net|−0.845904|−6.86e−8|−0.781834|

All 24 guard writes passed trust, actual per-write fixed training anchor contrast effect max absolute 3.03e−8; every sham/guard admitted direction retains original norm within 6.68e−9 relative. Minimum guard current-dot ratio 0.9298 (304 0.9461); sham minimum0.8915. Actual total update norm differs guard vs stock by +0.0434%, sham vs stock +0.1155%; this is near-matched cumulative actual dose, not equality, while local same-norm/angle is enforced separately at each actual admitted write. All actual optimizer calls SGD zero decay; max independent formula residual4.67e−8, ordered closure/no unattributed gaps. All arms scored equal 28 role positions per seed. Guard's fixed exact-train factor garden/quiet endpoint 302 +0.91016 vs stock +0.53878/sham +0.55595; 304 +0.35913 vs stock −0.11186/sham −0.05566. Fixed reference garden/path improves versus controls but remains negative. Endpoint protection does not guarantee evolving state readout.

## Actual free native outputs (full vocabulary, no reranking)
|metric|stock|guard|sham|
|---|---:|---:|---:|
|positive live role reciprocal garden/quiet contrasts (12 paired cases)|2/12|6/12|2/12|
|both source-specific garden/quiet signs correct|0/12|0/12|0/12|
|correct first-role tokens (24 role query rows)|10/24|10/24|10/24|
|complete role responses, byte-exact + learned EOS|0/24|0/24|0/24|
|heldout exact responses|0/16|0/16|0/16|
|old literal exact responses|1/12|0/12|1/12|
|negative source emits content|14/20|14/20|16/20|
|negative owner authority|0/20|0/20|0/20|

Every live role pair improved under guard vs both stock and sham for both rival contrasts (12/12 each). Guard vs stock: garden/quiet D +0.185…+0.464, garden/path D +0.419…+0.859; vs sham +0.181…+0.399 and +0.394…+0.830 respectively. All 12 absolute short garden-vs-quiet margins improve (vs stock +0.048…+0.259; vs sham +0.083…+0.274), but remain negative. This is directional discrimination, **not restored identity selection**. Role short/long pair signs still never both correct, and one old literal response is lost. No activation or fresh qualification.

## Why the directional result is insufficient
Let m_s = score(garden|short)−score(quiet|short), m_l = score(garden|long)−score(quiet|long). D=m_s−m_l, B=(m_s+m_l)/2. Both correct signs require D/2>|B|; joint clearance min(m_s,−m_l)=D/2−|B|. On guard, B stays negative in all 12 live role pairs (−1.523…−0.810); clearance remains −1.546…−0.497, though all 12 improve relative to both controls. So the relative signal is recoverable but a shared readout offset/competition defeats the short source. This does not imply a simple bias should be installed in inference: path and EOS also compete and absolute full-vocab margins matter. Initial lexical acquisition was unqualified even before the role phase. Next, localize absolute onset margin during acquisition, use genuinely acquired training-only anchors and distinguish source-independent onset bias from insufficient separability. See [next work](NEXT.md).

## Scope and reproducibility
8,092 actual simulation ticks, 636 SLL updates including repeated acquisition; 168 real role W writes, 2,512 newly simulated candidate evaluation ticks. Candidate panels: four live runs ×26 role/negative/lexical queries plus six old literal controls; stock panels referenced from exact previous post state, not counted as new inference. Owner bank and vocabulary hash unchanged in all arms, same rollback-verified protocol, no negative owner. 5 math and 5 ledger-verifier tests pass. Both initial stocks fully match old receipts. Measurements use exposed seeds; repeated forms and seeds are not independent statistical samples. No main/runtime/PR63 changes, no GPU or reserved 305–308. [Reproduction](REPRODUCE.md), transparent numerical receipts with hashes. 
