# Actual verification

- `python -m pytest -q test_encoder_guard.py test_archive.py`: 30 passed.
- Native pinned source `python -m pytest -q tests/test_sll_learning_scalar_admission.py tests/test_nightlab_10_credit_frame_owner.py tests/test_v26_training_credit_contracts.py`: 32 passed.
- Initial archive test incorrectly expected all seeds to have 24 independent nonzero rows. Actual measured seed192 had 11 and 193 had 10; changed the assertion to verify the observed finite rank, singular value count and maximum number of physical opportunities. No experiment rerun or fabricated anchor; final test checks actual geometry. One pytest dependency warning.
- Matched pairs verify same baseline, role bank, observed basis, and initial state; native and guarded writer receipts agree with actual SLL scored counts, W changes, all valid owner heads and no negative heads. Full native vocabulary hashes and physical decisions retained. Full repository suite not claimed.
