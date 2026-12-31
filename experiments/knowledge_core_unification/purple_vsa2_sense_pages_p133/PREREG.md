# P133 — adaptive domain-local pages for contextual sense M under load

P124/P125 eight conditional senses pass; monolithic numerical sense M
may lose coverage when many lexical addresses share context. Extend
to at least 48 lexical families×3 domains =144 addressed senses,
fixed width 256/512D, same P124 codebook and numerical read threshold.
Each sense intentionally opaque authored label (not natural semantic
gold). Actual Flat BPE lexical/context/role anchors from disjoint
external source clauses; independently acquired lexical anchor and
sense witnesses. New held names and two roles. Train initial 8 lexical
families, grow to 24 then 48; same θ. Adaptive domain-local binary
hash prefix pages max 8 cells, only address directory not sense answer.
Split overloaded leaf by lexical hash bit until within budget.
Global sense competition across ALL registered sense labels even when
reading local page, same margin and evidence-veto as monolithic.
No flat fallback. Source keys/receipt support exact and conflict local.
Compare monolithic M, strong equal-info flat factor, page bytes and
number of unchanged page pins, old retention on expansion, native
BPE role/cue qualification, unknown cross-domain lexical and
context mismatch. Two fresh Flat CPU seeds 10493/10499, zero physical
ticks. Gate paged >=95% correct and zero wrongs at each load/width,
old qualified outputs retained, improvement over monolithic at high
load on both seeds; disclose page/storage overhead not free width.
Conflict/revoke must localize. No factual or runtime authority.
