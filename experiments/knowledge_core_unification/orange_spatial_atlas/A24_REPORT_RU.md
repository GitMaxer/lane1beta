# A24 · Known-role perturbation: phase vs bipolar at equal noise dose

Three fresh BPE encoder seeds8901..8903, actual EWT/GUM/PUD source triples,
213 queries per load. Store exact observed bank; add identical random
perturbation to actual raw harmonic coordinates of two observed query
roles BEFORE phase or bipolar conversion. Each width uses same noise
prefix rescaled to equal relative L2 norm 0/.05/.15/.30. Paired bank,
known-role source, all 50,257 candidate competition. Not native speech.

Strict top1 at .30 relative noise (clean in parentheses):
| load | width | phase | bipolar |
|---:|---:|---:|---:|
|2|64|178/213 (213)|63/213 (213)|
|2|256|213 (213)|213 (213)|
|2|512|213 (213)|213 (213)|
|8|64|6 (15)|1 (20)|
|8|256|138 (200)|59 (202)|
|8|512|211 (213)|185 (213)|

Phase retains substantially more geometry at finite perturbation,
especially 64D load2 and 256/512 load8. Does not solve high-load 64D;
at zero noise bipolar slightly better on load8 in this panel.
No confidence-based source admission or reconstruction of unknown facts.
