"""Prospective corrective run: decouple HKB access from the legacy phase witness.

The original v1 experiment remains frozen. This changes only the evaluation
adapter's source eligibility: typed prompt evidence is sufficient for the
new native port. Legacy readout, teaching, target schedule, and budget are
unchanged. In stock, the same source scope remains observation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.knowledge_core_unification.native_knowledge_consolidation import campaign as base

_original_measure = base.measure


def measure(core, ids, cache, labels, trial, obs, encode, bank, arm, *, raw_stock=False):
    if raw_stock:
        return _original_measure(core, ids, cache, labels, trial, obs, encode, bank, arm, raw_stock=True)
    h = base.source(core, trial.prompt, bank.layout)
    before = bank.fingerprint()
    begin = base.old.Session.begin
    windows = []
    witness = []
    mode = 'observe' if arm == 'stock' else arm

    def wrapped(self, owner, prefix, pos, call):
        witness.append(self.binding.source is not None)
        if h is None:
            return begin(self, owner, prefix, pos, call)
        with owner.native_knowledge_session(bank, h, mode=mode, budget=base.BUDGET, max_gain=base.GAIN) as port:
            out = begin(self, owner, prefix, pos, call)
        windows.extend(port.windows)
        return out

    with base.hook(base.old.Session, 'begin', wrapped):
        r = base.old.measure(core, ids, cache, labels, trial, obs, encode, 'bound')
    base.require(bank.fingerprint() == before, 'free inference modified HKB')
    # The diagnostic counts all real port windows, not only legacy-qualified ones.
    base.require(h is not None and len(witness) == len(r['paths']), 'typed source or native path missing')
    for pos in range(len(r['paths'])):
        base.require(any(w['position'] == pos for w in windows), 'native source access missing')
    r.update(port_windows=windows, hkb_source=h.fingerprint, legacy_witness=witness,
             exact=r['ids'] == r['expected'] and r['finish'] == 'learned_eos')
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=base.SEEDS, required=True)
    p.add_argument('--arm', choices=base.ARMS, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with base.hook(base, 'measure', measure):
        result = base.campaign(a.assets, a.seed, a.arm)
    result['sensory_policy'] = 'typed_source_independent'
    a.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
    print('NKB_INDEPENDENT_DONE ' + json.dumps(dict(seed=a.seed, arm=a.arm, qualified=result['prequalified'],
        exact=sum(x['exact'] for x in result['final']), n=len(result['final']),
        pairs=result['final_pairs']['both_exact'], lexical_pairs=result['final_pairs']['both_non_eos_distinct_exact'],
        absent_legacy_witness=sum(not any(x['legacy_witness']) for x in result['final']),
        port_reached=sum(bool(x['port_windows']) for x in result['final']))), flush=True)


if __name__ == '__main__':
    main()
