# P128 — actual source-qualified batch read of existing M

P127 routes a source-derived sense address to real HKB field memory.
P105 already implemented layout-only page reconstruction; ASTRA
HKB05 improves search. Do not invent a competing index. Integrate
an ephemeral same-generation batch of independent qualified source
queries, reconstruct each HKB page at most once per batch, compare
existing raw Memory.recover (per query), page.unbind bulk SVD, and
existing P105 PagePlan (SciPy solver). No stored factual answer or
unbound content survives a batch; all candidate/factual checks still
executed per source, no role/sense shortcut or additional fact owner.
Current generation and content checked before using a batch page.
Memoized page decoding invalidated when batch closes, owner changes.

Two fresh Flat CPU seeds 10457/10459; exact same P127 author source
fixture, 96 actual source clauses/seed; query sense, scope, actor,
target and numeric field identical to P127 reader. Include missing
facts, repeated paraphrases. Randomize timing order by fixed seed,
median of 3 full batches each; report cold plan compilation, M
reconstruction counts/time, full lifecycle, ephemeral payload lower
bound, plan bytes, exact factual frames and <=1e-8 field parity.
After two admitted revisions, previously compiled readers reject;
new generation gives corrected target/field and protects unrelated
sources. Gate simple bulk >=1.2x full batch wall speed vs per-query
on each seed, all parity and stale checks. PagePlan promotion only
if incremental benefit over simple bulk both seeds. No runtime.
