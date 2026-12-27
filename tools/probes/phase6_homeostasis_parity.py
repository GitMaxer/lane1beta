"""Cross-checkout native Genesis homeostasis receipts + owner state.

Copy this script and test fixture to a neutral directory, place each pinned
checkout first on PYTHONPATH and compare output bytes. No external data.
"""
import json
import torch
from test_phase6_homeostasis_readbacks import make_synapse
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

rows = []
for seed in (17, 29, 53):
    for dtype in (torch.float16, torch.float32, torch.float64):
        for scenario in ('applied', 'no_budget', 'pathology', 'no_target', 'no_valid', 'disabled'):
            owner = make_synapse(seed, dtype, 'cpu', scenario)
            before = data_sha256(export_runtime_tree(owner))
            receipt = owner.homeostatic_scale(sigma_factor=1.13, rate=0. if scenario == 'no_budget' else .51)
            rows.append([seed, str(dtype), scenario, before, data_sha256(receipt),
                         data_sha256(export_runtime_tree(owner))])
print(json.dumps(rows))

from test_phase6_homeostasis_readbacks import pdsr_fixture, pdsr_step
rows = []
for seed in (17, 29, 53):
    for telemetry in (False, True):
        for scenario in ('silent', 'closed', 'mixed', 'full', 'nan_hint'):
            owner = pdsr_fixture(seed, 'cpu', telemetry)
            before = data_sha256(export_runtime_tree(owner))
            output = pdsr_step(owner, 'cpu', scenario)
            rows.append([seed, telemetry, scenario, before, data_sha256(output),
                         data_sha256(owner.get_telemetry()), data_sha256(export_runtime_tree(owner))])
print(json.dumps(rows))
