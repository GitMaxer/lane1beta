# Stage42 — same-owner exact train-provenance sparse bank migration
Fixed Stage18 stock acquired 2099/2111, must reproduce raw baseline panels
16/16 both and exactly replay 72 original imprints + 72 mixed sparse hash
receipts per seed. Validate reconstructed stock sparse bank AND IDF usage
against actual live acquired state, dense/trace hashes exact. Reversible
replacement of only sparse bank + usage and source address function, no
training or new tokens, no target/heldout fitting; old W, dense attractor,
salience, trace, representation, column weights, clock unchanged. Actual full
native16 queries on migrated owner, compare to prior mixed native panel
and stock (qualify raw/full-rank/clock parity); then exact owner restore.
This is complete-provenance case, not migration of unknown checkpoint.
No default/new production schema. Two guards.
