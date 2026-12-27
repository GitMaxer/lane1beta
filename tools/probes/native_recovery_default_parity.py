"""Cross-checkout default native generation receipts; no recovery or release.

Run with PYTHONPATH=<exact checkout>:<exact checkout>/tests. Commit-independent
output excludes timing only; each actual owner is restored with raw SHA.
"""
import json
import random

import numpy as np
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure, sha, CASE
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256

rows=[]
for seed in (17,29,53):
    for eventful in (False,True):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        with pytest.MonkeyPatch.context() as mp:
            core=configure(tiny.__wrapped__(mp),eventful)
            before=sha(core)
            r=run_native_generation_probe(core,[CASE],max_tokens=2)
            r.pop('seconds')
            assert sha(core)==before
            rows.append(dict(seed=seed,eventful=eventful,initial=before,report=data_sha256(r),restored=sha(core)))
            core.close()
print(json.dumps(rows))
