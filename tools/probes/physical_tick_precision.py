"""CPU physical tick controls. No production checkpoint or training corpus.

Run from the target checkout with PYTHONPATH=.:tests to compare the same
script against an earlier revision. --native-fixture uses the small Flat
test factory. The plateau sweep deliberately concentrates near threshold.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import random

import numpy as np
import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.core.dendrite import DendriticTree


def threshold_sweep(dtype, amp):
    tree = DendriticTree(2, 1, n_branch=1)
    tree.w_syn.fill_(1.)
    x = torch.linspace(1.175, 1.195, 201).unsqueeze(1)
    ca = torch.linspace(.05, 2., 256)
    volume = VolumeTransmission(ca.numel())
    with torch.autocast("cpu", dtype=dtype, enabled=amp):
        tree.step(x, torch.zeros(len(x), 2), dt=10.)
        volume.step(ca, torch.zeros_like(ca))
    return tree.branch_v, tree.plateau > 0, volume.no


def passive_decay(dtype, *, promote=False):
    v = VolumeTransmission(1, radius=0)
    if promote and "fp32_accumulation" not in inspect.signature(v.step).parameters:
        return None
    options = {"fp32_accumulation": True} if promote else {}
    names = ("no", "h2s", "ecb_field")
    for key in names:
        getattr(v, key).fill_(1.)
    z = torch.zeros(1, dtype=dtype)
    for _ in range(512):
        v.step(z, z, **options)
    return {key: getattr(v, key).item() for key in names}


def precision(dtype):
    voltage, plateau, no = threshold_sweep(dtype, False)
    mixed_v, mixed_p, mixed_no = threshold_sweep(dtype, True)
    return {
        "plateau_sites": plateau.numel(),
        "plateau_flips": int((plateau != mixed_p).sum()),
        "fp32_ignitions": int(plateau.sum()),
        "max_voltage_error": (voltage - mixed_v).abs().max().item(),
        "max_no_error": (no - mixed_no).abs().max().item(),
        "input_dtype_decay": passive_decay(dtype),
        "fp32_floor_decay": passive_decay(dtype, promote=True),
    }


def native_fixture(learn, coupling):
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.integrated import IntegrationConfig
    from ziwago.organism.trainer_handoff import data_sha256

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    core = tiny_core()
    cfg = IntegrationConfig(volume_h2s_nmda_enabled=coupling)
    core.enable_integrated_organism(config=cfg)
    core.learning_enabled = core.life.learning_enabled = learn
    core.life.volume.h2s[:32] = .75
    hashes = [data_sha256(core.export_runtime_state())]
    for i in range(8):
        core.life.tick(core, torch.linspace(.01, .9, 64).roll(5 * i), route_lock_ids=[0, 1])
        hashes.append(data_sha256(core.export_runtime_state()))
    return dict(learning_enabled=learn, h2s_nmda_enabled=coupling,
                physical_ticks=core.chemistry.tick, state_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {
        "torch": torch.__version__, "device": "cpu", "g3": False,
        "decay_reference_512ms": {name: math.exp(-512 / tau) for name, tau in
                                   (("no", 1000), ("h2s", 60000), ("ecb_field", 10000))},
        "precision": {str(dt): precision(dt) for dt in (torch.float16, torch.bfloat16)},
    }
    if args.native_fixture:
        result["flat_2x32"] = [native_fixture(False, False), native_fixture(True, True)]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
