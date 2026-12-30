# A4 — realistic taxonomy scaling stress: clear negative, mechanism localized

Three independent fresh seeds211/223/227, two sensor laws × two old/new imbalance × two sensor phases × two tiers =48 actual runs, 3/3 tests. Small148 labels/128D (128 leaves), large1184 labels/512D (1024 leaves +128 overlapping parent +32 grand). New-heavy same old cohort and nested new observation prefix, 4x new rows vs balanced. Fixed distinct old/new/heldout combinations, 8 facets, high-order≥4 new values, no hidden identities in inference. New sensor shift seen in new phase training under nonstationarity, old original and shifted evaluation separate. All rank/threshold selection train/validation only.

Actual one-thread small3.010s peak43644KiB, large46.159s peak265240KiB. Additional TRAIN-only objective audit20.037s peak231672KiB; no heldout retuning. No native/source/public changes.

## Quality and capacity

Average high-order leaf microF1 over24 per tier:

| Tier | Dense incremental | Stable reuse | Matched-rank refactor | 8-anchor protected |
|---|---:|---:|---:|---:|
| Small | **.888** | .688 | .583 | .691 |
| Large | **.522** | .274 | .176 | .221 |

Large full multilabel exact0 for every model. Large reuse parent .507 vs dense .544, grand .791 vs dense .791. Small grand all1 (saturated, not meaningful semantic proof). This is a genuine scaling failure compared with A3. Old ranks42→74 small and170→298 large; exact old IDs/basis/coordinates all48/48. Actual protected old anchor score max1.998e-15 small /3.775e-15 large, not all heldout. Rank caps saturated all conditions before planned spectral .98; large old captured .906–.916, residual .635–.714, full refactor total .952–.966.

Large high-order F1 by condition (stationary→nonstationary, balanced vs new-heavy), dense / reuse / refactor / protected:
- Additive stationary balanced .609/.143/.167/.142; new-heavy .884/.786/.125/.597.
- Additive nonstationary balanced .410/.067/.090/.065; new-heavy .738/.444/.073/.440.
- Entangled stationary balanced .376/.289/.231/.284; new-heavy .595/.163/.331/.024.
- Entangled nonstationary balanced .227/.129/.155/.126; new-heavy .338/.174/.237/.089.

Do not hide instability: large stationary entangled new-heavy old F1 dense .877, reuse .218, refactor .753, protected .041; new-heavy nonstationary old dense .969, reuse .548, refactor .877, protected .346. Stable geometry and anchor equalities do not protect general knowledge; objective drives compromised membership. All raw metrics, thresholds, parent/grand/old-shift and macro in raw_A4 files. Sparse evidence graph uses actual observed co-support counts, raw edges6260–6308, only1937–2029 independently witnessed confirmed under large. Yet high-order reuse adds mean287 false positives via graph closure; no reliable hierarchy semantics.

## Exact payload/timing and arithmetic revision

Large numeric inference bytes reuse/refactor/protected4,045,648 vs dense4,859,136 (−16.7%); common update stats6,964,488B both (Gram+cross, excludes temporary eigensolves). Small reuse163,984 > dense152,736, update stats285,864. Large median3 prediction per512-row high-order batch mean reuse5.73ms vs dense6.24ms (~8% speed), refactor5.44ms. Small reuse.170ms vs dense.125ms slower. Large measured growth fit reuse109.4ms vs dense18.46ms, refactor72.52, protection28.97 additional fit; common stats131.5ms. Actual process RSS above. These modest compute savings are not worth quality loss.

One actual new record sensory+label correction (fixed row) updates sufficient stats by exact algebra; independent full corrected replay different block size. Large max gram1.592e-12/cross1.819e-12, dense coefficient max2.63e-13, fixed-axis reuse2.02e-13; small lower. Large update+solves avg32.51ms vs full replay+solves166.42ms. Arithmetic consistency, not bitwise exact or native/semantic unlearning.

## Failure localization: training objective energy dominated by broad frequent labels

Independent TRAIN-only audit across all24 large conditions, no final test selection. Dense weighted regression objective energy average by label group:
- Leaves1024 labels: **13.71%** of total weighted energy; reuse captures65.58% of that group, refactor71.20%.
- Parents128: 28.54%; reuse99.13%, refactor99.81%.
- Grand32: **57.75%**; reuse99.90%, refactor99.95%.

Thus coarse high-frequency memberships monopolize the common spectral objective despite enormous rare leaf taxonomy. Fixed rank refactor captures even more coarse energy yet can generalize worse on novel rare combinations; train weighted reconstruction objective does not measure heldout identity. This is measured group-energy imbalance and strong plausible mechanism, not sole causal proof. Next A5 should reallocate same numeric budget by frequency-balanced group/facet conditioned axes, local private memberships and mixed shared/private feature geometry; compare dense strong control and A4 unweighted, test nonstationarity, imbalance, rare label coverage and actual cost. No post-outcome rank tuning or promotion.
