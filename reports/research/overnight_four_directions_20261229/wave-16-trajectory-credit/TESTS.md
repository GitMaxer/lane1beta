# Reproduction and tests
Native pin 4aa429014f4a06ddc96b5140081389e98d477b6b, checked clean, prepared public GPT2 assets and CPU torch/pytest from earlier waves. Add Wave09, 12, 13, 14 and 15 helper directories to PYTHONPATH as illustrated in env.sh. CPU single-thread. All scripts here are research-only and use actual native trainer/generator; no native file edits or output whitelists.
```bash
# From this directory; ASSETS is the authorized public asset directory.
for a in native last_eos span_eos span_all span_trust; do python sequence.py --assets "$ASSETS" --dir . --seed 181 --arm "$a"; done
for seed in 182 183 184; do
  for a in native span_all span_trust; do python sequence.py --assets "$ASSETS" --dir . --seed "$seed" --arm "$a"; done
done
for seed in 181 182 184; do python sequence.py --assets "$ASSETS" --dir . --seed "$seed" --arm bank_span; done
for seed in 183 184; do
  for a in native span_trust; do python sequence.py --assets "$ASSETS" --dir . --seed "$seed" --arm "$a" --prefix-role; done
done
python sequence.py --assets "$ASSETS" --dir . --seed 182 --arm span_trust --prefix-role
mkdir -p early
python sequence.py --assets "$ASSETS" --dir early --seed 184 --arm span_trust --prefix-role --waves 4
python guard_controls.py --assets "$ASSETS" --dir . --seed 181 --arm span_all
python guard_controls.py --assets "$ASSETS" --dir . --seed 182 --arm span_trust
python recovery.py --assets "$ASSETS" --dir .
python retention.py --assets "$ASSETS" --dir .
python position_transfer.py --assets "$ASSETS" --dir . --seed 182 --arm bank_span --mode standard
python position_transfer.py --assets "$ASSETS" --dir . --seed 184 --arm span_trust --mode early
python position_transfer.py --assets "$ASSETS" --dir . --seed 184 --arm span_trust --mode recovery
python position_transfer.py --assets "$ASSETS" --dir . --seed 182 --arm bank_span --mode standard --mix
python position_teacher.py --assets "$ASSETS" --dir .
python alignment.py --assets "$ASSETS" --dir .
python alignment.py --assets "$ASSETS" --dir . --mix-eval
python prefix_geometry.py --assets "$ASSETS" --dir .
python summarize.py --dir .
python excerpt.py --dir .
python -m pytest -q -p no:cacheprovider test_span.py test_lease.py /path/pin/tests/test_tdr_vote_provenance.py /path/pin/tests/test_dual_hippocampus.py
python -m pytest -q -p no:cacheprovider test_position.py test_prefix.py
python -m pytest -q -p no:cacheprovider test_actual.py
```
Original seed181 native/last_eos/span_eos/span_all teacher probes predate adaptation reset correction; final script aligns teacher first state to native public path; original actual free decisions and trainer unchanged. Bank, trust, and prefix arms explicitly follow-up; initial calibration.json remains immutable (no all-six passing arm). Final actual local archived receipts are verified in manifest; reproducibility small floating differences across other hardware not presumed. Final focused test counts 61+10+24=95 passed, no skips/failures. Initial universal prefix uniqueness test deliberately retained as known exact counterexample to auxiliary cue (not claimed fixed). No GPU.
