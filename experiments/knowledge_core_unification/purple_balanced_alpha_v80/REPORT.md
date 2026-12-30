# P80 — Balanced initialization-only branch-to-soma coefficient allocation (NO-GO)

## Motivation and scope

P71 (`../purple_dendritic_zoning_v71`) found that typed input lanes increased intended branch differences but did not improve somatic factor selectivity. P76 (`../purple_dendritic_seam_v76`) localized the role-ratio reversal to the positive branch-to-soma `alpha` weighted sum; reversal was already degraded at prebranch projection. Could the existing positive alpha coefficients be distributed across branches to preserve more relevant differences, without raising dimension, parameter count, total positive dose, or changing the native equations?

Only actual detached `DendriticTree.step` from common pin `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` (native file SHA256 `2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523`) was used. D64, K7, N64, six predeclared initial seeds 19/37/71/103/157/251. No model owner trained, no synapses modified after initialization, no output token or target used. P71 has 32 actual sealed V17f source-only base vectors; the factor-typed component stimuli here are constructed from those source vectors and source metadata, NOT actual observed cortical x_ff. Role, ordered entity reversal, attribute kind, and same-identity wrapper/context distinctions are measured in a restricted 2×2×2×2 factorial per entity family. These are not seven anatomical semantic layers, evidence of biological fidelity, autonomous organism behavior, or learned language.

## Fixed design

For each native positive alpha row, sort its existing seven weights descending, assign rank r to branch `(row_index + p[r]) % 7`. Twelve maps are fixed affine permutations `p[r]=(a*r+b)%7`, a=1..6, b∈{0,3}. Each complete seven-neuron block occupies all branches once per rank; over N64, branch/rank counts are 9 or 10. Exact per-neuron weight multiset, L1/L2 budgets in an order-independent reduction, global total dose, original per-branch fan-in and native basal, cascade, and ADCG parameter values remain matched. No increase in dimensions or new trainable values; per-column doses are **not exact to stock**, largest relative discrepancy across selected seed/branch 5.91% (range by seed 2.60–5.91%). The selected map vs cyclic shift control has exact column-dose multiset (column rotation). Neutral apical potential, zero previous somatic spike, dt1, 32 ticks. Each trajectory is freshly reset.

FIT family R20/R22 (16 sources) only selects a map per seed, maximizing min then mean of the six role/reversal/attribute relative-distance-minus-wrapper gaps at ticks4 and32. First map wins exact ties. HELD R24/R26 never enters the selection; the selected map and all control maps run on HELD at primary gain1 and a fixed gain4 stress. Sources already exposed in P71/P76, so HELD means held from this map choice, NOT independent unseen corpus. Six seeds are separate component initializations, not six organisms or biological trials. Eight source pairs per factor and split. Attribute kind changes source vocabulary/content as well as requested attribute, so its label is restricted to this panel.

Controls: stock random mask with source-typed inputs/original alpha; typed mask/original alpha; deranged mask/original alpha; typed mask/fixed cyclic (a=1,b=0); typed mask/selected rank map shifted one branch; deranged mask/selected map; random mask/selected map. Same selected map replay on FIT independently checks exact soma output. The strict gate, specified in code before outcomes, requires every role/reversal/attribute selectivity gap to exceed the strongest corresponding gap across all seven controls, no raw normalized semantic separation loss vs typed native, no increase in wrapper nuisance or plateau/saturation, at both ticks. Require at least 4/6 seeds on FIT and HELD primary; stress is diagnostic, not used to fit. A strict control tie is not a win. This is a conservative candidate-acceptance screen, not proof of an architecture impossibility.

## Results

6,912 actual batched native calls / 110,592 component-source steps (16 stimuli/call), 288 branch-upstream equality checks (branch voltage, plateau timer, activation, on state) across matching layouts/inputs, exact alpha-sum to native soma equation verified, no parameter change during trajectory. Six independent FIT-selected map replays were exact. All 4 unit tests pass; complete raw JSON byte-identical across full reruns.

**Candidate gate 0/6 FIT, 0/6 HELD gain1; 0/6 HELD gain4. No promotion.** In fact all 36 HELD gain1 semantic-factor × tick × seed gap checks fail to exceed the strongest controls, not just the composite screen. The candidate improves several mean gaps within the typed layout but not against a competitive random/deranged layout.

Mean of six initializations' mean pair relative distances (difference norm / joint signal norm), gain1 tick32:

| Arm | FIT role | FIT reversal | FIT attribute | FIT wrapper | HELD role | HELD reversal | HELD attribute | HELD wrapper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random stock | .005992 | .008209 | .007251 | .004118 | .005867 | .006951 | .006602 | .003929 |
| typed stock | .004719 | .005929 | .006453 | .007491 | .004950 | .004929 | .006784 | .008172 |
| deranged stock | .003244 | .006472 | .004202 | .004561 | .003332 | .011831 | .004178 | .004629 |
| typed fixed cyclic | .004845 | .006142 | .006461 | .007437 | .005087 | .005050 | .006796 | .008126 |
| typed shifted selected | .004671 | .006161 | .006562 | .007261 | .004901 | .005064 | .006875 | .007917 |
| deranged selected | .003337 | .006354 | .004338 | .004476 | .003434 | .011872 | .004305 | .004569 |
| random selected | .006027 | .008099 | .007406 | .004066 | .005896 | .007233 | .006755 | .003923 |
| typed selected candidate | .004913 | .006198 | .006551 | .007188 | .005123 | .005054 | .006869 | .007848 |

The apparent aggregate gain versus typed native at held tick32: role rises 3/6 seeds; reversal 5/6; attribute 3/6; nuisance also increases in 3/6. Mean of per-seed median raw L2 distances changes for role .38289→.39673, reversal .38480→.39474, attribute .51851→.52638, nuisance .63423→.60800. No exact semantic or wrapper aliases in the candidate at either primary tick, but simple non-aliasing is not good selectivity.

HELD gain4 tick32: typed native role/reverse/attribute/wrapper .014718/.012917/.029020/.041229; candidate .014622/.013164/.029303/.040801; random stock .022144/.021219/.025005/.014271. Candidate saturation .04150 vs typed native .04036 vs random stock .02865; candidate/typed native plateau fraction exact .0535714; random stock .0550595. This is not a robust correction of P76's somatic compression.

## Consequence

The constrained initialization mechanism is rejected, not the general hypothesis that branch selectivity could be useful. Preserving positive row mass and rearranging existing alpha slightly changes output geometry, but nonselective wrapper effects remain large, and native random stock/deranged control solutions dominate. Simply promoting typed branch zoning or balanced alpha now would risk brittle representation without evidence of organism learning. A future proposal needs genuinely discriminative branch-specific transfer with lawful source controls, validated on naturally observed x_ff and end-to-end acquired answers. No runtime/default/owner/GPU action is authorized by this component result.

## Reproduction

From exact common native checkout with project dependencies (Torch CPU; one thread):

```sh
export PYTHONPATH="/path/to/common:${PYTHONPATH:-}"
export P71_DIR=/path/to/Purple/experiments/knowledge_core_unification/purple_dendritic_zoning_v71
cd /path/to/Purple/experiments/knowledge_core_unification/purple_balanced_alpha_v80
sha256sum -c SHA256SUMS
python test_initialize.py
python initialize.py --p71 "$P71_DIR" --out /tmp/p80-replay.json
gzip -dc RESULTS.json.gz | cmp - /tmp/p80-replay.json
```

The runner validates exact donor source hashes, uses only FIT source rows for map selection, and fails closed on upstream or conservation mismatch. `RESULTS.json.gz` contains source splits, actual init and branch/soma digests, exact fit scores for all maps, per-arm raw/relative pair observations, and per-seed failure reasons. No large external files, no target/override in runtime.
