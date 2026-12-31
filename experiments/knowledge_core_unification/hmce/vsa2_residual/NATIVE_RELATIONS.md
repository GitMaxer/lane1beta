# Wave15 — actual native sensory relation transfer

The synthetic low-rank residual study is **not** evidence of native relational
acquisition. This follow-up tests the same frozen-basis/mutable-operator
principle on actual source/target sensory vector pairs from Wave14 runtime
a56e3ca. Two disposable 2×128 Flat CPU owners (seeds 8311/8317), Torch 2.9.1,
NumPy 2.3.5. Original full 50,257 GPT2 vocabulary and merges pinned by byte
hash; actual get_vec64, compute_stimulus_vec64, and normal temporal codec.
No modified runtime, physical MESH/neuronal learning, decoder, target
token competition or generation. Both chemistry/cortex clocks remain 0→0.

Per seed: 480 source/target paired authored observations and 48 independent
two-hop queries, 1,056 distinct single-BPE opaque capitalized lexical IDs,
each ID assigned to exactly one pair group across operations and all splits.
The same lexical fixtures are compared across both organism seeds, not
2,112 independent identities. 7,728 native token observations and 70,656
actual temporal codec events per seed. Basis fit / basis selection / M fit /
M validation / held same template / held new template = 48/40/64/40/24/24
pairs per relation. Two relations: role swap A handed note to B → B handed
note to A, and verbal paraphrase A handed note to B → B received note from A.
New template uses delivered/parcel, never used in fitting or validation.
All target sensory vectors come from actual separately encoded text.
These are artificial controlled semantic relations, not independently
witnessed facts.

Five source-only representations: actual stock64 repeated four times
without added rank; ordered256 uses normalized actual stock, signed temporal
position, first-half token vector mean and adjacent transition; repeated
ordered512 is an equal-information width control; extended512 adds four
source-derived features, not independent sources. Explicit mention slots
256 uses the two **authored** mention positions (actual native BPE token
vectors) and non-mention context summaries. It is an oracle representation
diagnostic, not learned role typing. Its fixed block-swap control uses
only source features and the known operation; it is not a learned
predictor, not a decoder output or target-name injection.

Basis selection tries rank4/8/16/24/32, fixed .02 aggregate/.10 per-example
residual projection loss. M independent validation .1/.4 relative error
thresholds from prior experiments; no adjustment after held outcomes.
Relative squared error = sum ||prediction−target||² / sum ||source−target||².
Correct means per-row ratio ≤.1 with nonzero target change; no-change
sensory collisions are reported separately. A certified prediction may still
be wrong, and an abstention is not counted correct.

## Findings

**Role swap:** all 10 seed×representation models refused to select a
rank≤32. No qualified prediction on 480 held role-swap/model decisions;
no two-hop admitted (0/480). No exact source==target sensory collision
in the tested held panels. Raw fixed-rank32 diagnostics on known template
ordered256 relative error .577/.594; dense affine including matching
basis-calibration observations .170/.193. Repeating ordered512 changes
no meaningful result; extended512 raw .603/.602. Width alone does not
resolve role transfer. Explicit mention block permutation was **96/96**
bitwise-zero-error across same and new templates, both seeds. Raw learned
rank32 in those slots still .45–.48 relative error. A suitable typed
role-separated representation + appropriate structured operator family
could make this relation identifiable; we do not claim the organism has
learned the role extraction or permutation.

**Verbal paraphrase:** only stock_repeat256 selected rank4 and passed
validation in both seeds. Same-template held names 48/48 correct (relative
.01966/.02942); mean-delta baseline also 48/48 (.02052/.01965).
Thus the signal is largely a template-specific vector displacement,
not verified transferable semantic law. On the new verb/object template,
the caller deliberately used the same coarse context key: **0 correct,
47 wrong admitted, 1 refused**; relative .91055/1.07108. The empirical
norm/leverage gate does not detect this semantic scope shift. This is
a real limitation of the current admission design, not an endorsement
of applying a certified relation outside source-qualified context.
Ordered and extended representations did not produce further admitted
relations. The strongest unqualified dense controls are retained.

**Implication:** before using learned hyperdimensional operators for
world knowledge, the input interface must preserve typed role/mention
blocks and independently qualified source context. Dense or low-rank
numeric similarity alone cannot prove semantic transfer, and more
coordinates do not create missing structure. Keep positive synthetic
operator transfer as evidence only for its matched family. Stage 5/6
remain deferred.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.native_relation_probe --root . --assets /path/to/asset_root --seeds 8311 8317
```

The asset root contains data/gpt2/vocab.json and merges.txt; runtime may
require tracked syntax assets. The two compact seed result JSONs preserve
every metric value and all rank probes. The `metrics_fields` array maps
each metric vector to the original named fields. The runner emits the
same report in expanded JSON following RESULT_JSON_BEGIN; compacting
replaces each relation or composition metric dict with its ordered fields.
Exact code/file hashes and original assets are included in each result.
Timings, model storage superiority, language accuracy and native
physiological acquisition are not claimed.
