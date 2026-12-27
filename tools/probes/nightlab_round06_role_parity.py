"""Independent combined native CA3 role-span parity on documented synthetic cases."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from test_nightlab_06_role_memory import _learn,_imprint,tiny_core
from ziwago.organism.trainer_handoff import data_sha256


def run(cases):
    torch.set_num_threads(1)
    rows=[]
    for i,case in enumerate(cases):
        random.seed(1906+i);np.random.seed(1906+i);torch.manual_seed(1906+i)
        core=tiny_core()
        binder=core.role_filler_binder
        if case["roles"]:_learn(binder,case["roles"])
        for pole in case["source_poles"]:_imprint(core,pole)
        before=data_sha256(core.export_runtime_state())
        bindings=binder.extract_slot_bindings(case["prompt"])
        rewritten=binder.rewrite_utterance_to_canonical_for_ca3(case["prompt"],bindings)
        out=core.compute_clause_attractor_poles(case["prompt"])
        rows.append(dict(prompt=case["prompt"],roles=case["roles"],bindings=bindings,
                         rewritten=rewritten,pole_indices=core.last_selected_ca3_pole_indices,
                         before=before,after=data_sha256(core.export_runtime_state()),
                         raw_output=data_sha256(out)))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cases",required=True);a=p.parse_args()
    cases=json.loads(Path(a.cases).read_text())["ordinary_shared_records"]
    print(json.dumps(run(cases),sort_keys=True,separators=(",",":")))
