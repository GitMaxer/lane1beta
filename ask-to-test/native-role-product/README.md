# Existing native role-product onset: ordered trained role axis vs unsigned control

Source [a1666d0](https://github.com/GitMaxer/lane1beta/commit/a1666d01d7dfccb0d9ec6ebb15177b300e8a4844), CPU 16×1024, seeds173/191. Native CoincidenceLanguageLoop "role-product" mode chosen before output vocabulary fit, no source changes. Native observed 64D first inputs from the genuine prior matched diversity credit, teacher metadata only: paired same assignment/scene with queried first vs second referent. Fit existing fit_ordered_basis(x,.1) from ordered pairs, or existing fit_product(pairs) unsigned SVD on identical pairs. No labels/answer IDs, prompt parsing, or role mapping passed to these calibration functions; target IDs used only for the already-native W fitting. Role basis installed on fresh disposable owner; exact previous initial W verified; intentional architecture/calibration changes, not identical whole owner across modes.

Actual native physical teacher capture repeated all64 training rows per seed/mode, then use precisely same previously matched credit list (116/122, including EOS preceding target strata). All selected event positions still available; source role-product population-block transformation exactly predicts actual native feature bytes **128/128 for all four completed captures** (including unchanged later positions and eventless). Four new full native guard runs exit0; one unsigned191 run interrupted by executor detach after partial capture; no claims from partial, preserved and rerun completed. Native full fitted owner/non-W rollback exact within each arm and native budget accounting valid. Same independent 16 new scenes/wording and8 original train anchor prompts per arm as prior contrast alignment. Actual 96 new free evaluations; baseline 48 from previous exact same panel.

| Mode | Train calibration signs | Heldout role signs | Anchor exact+EOS | Heldout exact+EOS | Heldout all4 | Heldout premature EOS |
|---|---:|---:|---:|---:|---:|---:|
| Native consistent baseline | n/a | n/a | 12/16 | 9/32 | 0/8 | 8 |
| Ordered role-product | 126/128 | 15/32 | 13/16 | 10/32 | 0/8 | 0 |
| Unsigned role-product | train-only SVD | 13/32 | 11/16 | 6/32 | 0/8 | 0 |

Ordered calibration learns the posed referent order almost perfectly on train (63/64 each seed), but actual unseen physical afferent signs near chance, median oriented heldout role margin −.02244. Actual ordered heldout target margin median −.04685 vs stock frozen crossed W baseline −.23690, but association margin within same family **−.08371** vs baseline −.03427; 7 gains/6 losses, heldout full-four scene still 0/8. Unsigned −.14750 target margin, 2 gains/5 losses. Both new modes remove premature EOS on this exact novel panel, but no overall reliable four-cell transfer; same missing Mesh post selection1/32 in each (not solved by representation). Role-axis calibration and observed role sign transfer are separate from target association. No default activation.

Next actual native aligned-product adds train-only paired event transport for same known assignment/ref under different object/query renditions. It is not a hand-coded role or answer resolver. Compare same exact matched credit and reserved full factorial scene gate; if marginal scores improve without all4, remain explicit about limited result.

Reproduce from ledger root with exact pinned source, public GPT-2 assets and prior matched-diversity captures/fit receipts:

```bash
export PYTHONPATH="/path/to/pinned/source"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for mode in ordered unsigned; do
 for seed in 173 191; do
  python ask-to-test/baseline/linux_guard.py python \
   ask-to-test/native-role-product/native_learned_role_product.py --assets /path/to/public/assets \
   --seed "$seed" --calibration "$mode" \
   --capture "ask-to-test/training-diversity/capture-seed${seed}.jsonl.gz" \
   --fit-reference "ask-to-test/training-diversity/fit-seed${seed}.jsonl.gz"
 done
done
```

[Summary](summary.json), [recompute](analyze.py), four compressed native captures/free receipts, Linux guards, interrupted partial. Peak3322–3326MiB. No full-vocab language, native online physiology, or whole-organism memory claim.
