"""Night Lab 02 physical calcium conservation CPU probe.

Run from the desired pinned checkout with PYTHONPATH=$PWD:$PWD/tests and the
same Python/PyTorch environment. To reproduce baseline before copying this
probe, use its absolute path in the candidate checkout with baseline cwd and
PYTHONPATH. --parity compares ordinary native trajectories byte for byte.
All fixtures are synthetic and use real native pool/Flat owner entry points;
no checkpoint or GPU access.
"""
from __future__ import annotations

import argparse
import json
import math

import torch

from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool


def matrix():
    rows = []
    for dt, tau, scale in [(1., .2, 8.), (5., 1., 8.), (1., .30, 8.),
                           (1., 400., 8.), (10., 1., 8.), (1., .2, 4.)]:
        for b in (1, 3):
            for dtype in (torch.float32, torch.float64):
                p = USNeuronPool(3, USNeuronCfg(dt=dt, tau_ca=tau, stochastic=False))
                p.reset_state(b, dtype=dtype)
                p.ca.fill_(3.)
                p.refr.fill_(1.)
                z = torch.zeros((b, 3), dtype=dtype)
                projected = p.project_idle_state(dt, calcium_clearance_scale=scale)['ca']
                o = p.step(z, z, z, i_ext=120., calcium_clearance_scale=scale,
                           capture_refractory_dwell=True)
                expected = 3. * math.exp(-dt * scale / tau)
                got = float(p.ca[0, 0])
                rows.append(dict(dt=dt, tau=tau, scale=scale, b=b, dtype=str(dtype), active=got,
                                 projected=float(projected[0, 0]), expected=expected,
                                 relative_error=abs(got - expected) / expected if expected else None,
                                 spikes=int(o.s.sum()),
                                 qualifying=o.refractory_dwell_summary['qualifying_count'],
                                 refr_after=float(p.refr[0, 0]), removed=p.last_scco_ca_removed))
    return rows


def parity():
    from test_scco_integration import reduced
    from ziwago.organism.trainer_handoff import data_sha256
    rows = []
    for mode in ('off', 'calcium', 'calcium_costly'):
        c = reduced(91, zones=2, width=32)
        c.learning_enabled = False
        if mode != 'off':
            c.scco_metabolic_mode = mode
        g = torch.Generator().manual_seed(1512)
        rows.append((mode, 'initial', data_sha256(c.export_runtime_state())))
        for i in range(24):
            if i == 12:
                c.chemistry.request_sleep()
            x = torch.rand(64, generator=g)
            out = c.life.tick(c, x, capture_refractory_dwell=True)
            rows.append((mode, i, data_sha256(c.export_runtime_state()),
                         data_sha256(out.zone_event_frames[-1].refractory_dwell_by_zone),
                         data_sha256(out.combined_spikes)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parity', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(parity() if args.parity else matrix()))


if __name__ == '__main__':
    main()
