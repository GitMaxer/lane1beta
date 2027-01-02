# R27 joint source-cell and shared packed-model uncertainty

Detached numeric ranking only. This combines the existing G109/G110
directed triangular target cell bounds and GEO41 nested model
coefficient radius. Query x is fixed actual normalized coordinate,
target y is in current explicitly supplied product simplex cells,
and the reference directed FP64 score is

    s(y;A,p) = (-2 x^T A y + p^T (y⊙y))/D, p>=0, D=12.

At current actual decoded GEO41 center theta_hat, G109/G110 yields
a conservative score interval [L_i,H_i] for every source cell i.
The model's analytic per-column radius r_j bounds every coefficient
error in A column j, and r_p bounds penalty coefficients. Let
[lo_ij,hi_ij] be outward normalized coordinate boxes enclosing each
triangular facet including the existing admitted simplex/cell
normalization slack and conservative FP64 vertex arithmetic. Also
bound squared coordinates in [qlo_ij,qhi_ij], with zero lower
when the coordinate interval crosses zero.

For two actual candidate cells j and i, the shared model error on
the **difference**, not independent score errors, obeys

    E_ji = (2 ||x||_1 ∑_l r_l sup |y_jl-y_il|
             + r_p ∑_l sup |y_jl²-y_il²|)/D.

This follows directly by subtracting the directed polynomial
with the same unknown model coefficients, then triangle inequality.
Each supremum uses the outward difference of actual available
coordinate/square intervals. No candidate-center assumption, no
independence of coefficients across candidates, no hidden target
value. All uncertainty terms accumulated outward. Additional
GEO41 finite coefficient decoding guard and conservative FP64
reference score operation margin applied using outward feature
magnitudes. Center G109/G110 interval margin retained. Thus

    true score_j - true score_i >= L_j - H_i - E_ji - guard.

Also compute independent combined score intervals using individual
magnitude errors. Take the stronger of independent gap and shared
gap, both valid. Strict winner only if all actual supplied
available competitors have gap lower >0 against it. Ties remain
possible; candidate dominated by an explicit certified gap may
leave numeric possible set. Unknown whole candidate always prevents
strict winner and remains possible. Missing observed facets stay
full simplex at depth0, never extrapolated or refined. A numeric
certificate is not a factual relation, source authority or native
readout action.

Policy uses only current cell prefixes, current decoded model
planes/radii, available/known mask and declared quotas. Fixed16
one-shot bulk and progressive source round8, fixed8 progressive,
joint adaptive starts at8. At an ambiguous boundary estimate
model-error reduction from actual shared column radius term
(8→12→16 radius reduces by .9375 each step); estimate cell
reduction from current facet center score width and radius-weighted
coordinate span. Compare estimated benefit per command+payload
byte for up to3 model columns vs up to8 observed source facets.
This is a non-anticipating **heuristic**, not a guaranteed value
of information; no original full model or unrevealed child used
in decisions. A complete round request is fixed before the
producer reveals any child; exact nested prefix and requested
wire parity verified. Model commands contain only column ids,
tiers infer next plane; actual decode occurs only at model
revision. Model change recomputes all candidates; cell round
only affected candidates' center intervals, then joint gap matrix.

Cell round wire G114 u16 count+u16(candidate8,facet6,child2);
model round u8 count+u8 column IDs with next tier implicit and
6B per actual bitplane chunk. Both replay independently. Report
resident model bytes (all planes, no phantom memory reduction),
unique model read bytes, repeated decode bytes, model commands,
logical source bits, actual cell round commands, final cell
packet bytes, score evaluations and process CPU. Direct full
normalized target FP64 and raw simplex probability byte counts
separate. This is a conservative logical/local computation proxy,
not physical HKB/network I/O, native firing, energy or semantics.
No runtime/default change.
