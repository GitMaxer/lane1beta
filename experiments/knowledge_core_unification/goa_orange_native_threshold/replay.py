"""Post-hoc exact reproducibility replay of one HELD owner, not a new trial.

The calibration policy and recorded held seed are fixed; no new candidate
search or fitting. Compare every captured non-timing evidence field after a
fresh same-seed reconstruction. Report repeat ticks separately.
"""
from __future__ import annotations

import gzip, json, tempfile
from hashlib import sha256
from pathlib import Path

import torch

from .threshold import SOURCE,HELD_SEEDS,choose_policy,run_held_owner,_fixture_root


def _without_timing(v):
    if isinstance(v,dict):return {k:_without_timing(x) for k,x in v.items() if not (k.endswith('_ns') or k=='elapsed_ns')}
    if isinstance(v,(list,tuple)):return [_without_timing(x) for x in v]
    return v


def _seal(v):return sha256(json.dumps(_without_timing(v),allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def run(cal,held,seed):
    if cal['source']!=SOURCE or held['source']!=SOURCE or held['policy']!=cal['policy'] or choose_policy(cal['rows'])!=cal['policy'] or seed not in HELD_SEEDS:
        raise ValueError('fixed recorded held/calibration source required')
    original=next(r for r in held['rows'] if r['seed']==seed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        replay=run_held_owner(seed,_fixture_root(td),cal['policy'])
    a,b=_seal(original),_seal(replay)
    measured=[]
    for x,y in zip(original.get('panels',()),replay.get('panels',()),strict=True):
        rows=[]
        for k,r in x.get('arms',{}).items():
            q=y['arms'][k]
            fields=('input_sha','ca3_sha','ca3_history','tokens','finish','ticks','columns','frames','pyr','physical','doses','receipt')
            equal={f:_seal(r.get(f))==_seal(q.get(f)) for f in fields}
            rows.append(dict(arm=k,equal=equal))
        measured.append(dict(warm_ticks=x['warm_ticks'],parent_exact=x.get('parent')==y.get('parent'),
                             bank_exact=x.get('bank_sha')==y.get('bank_sha'),weight_exact=x.get('weight_sha')==y.get('weight_sha'),
                             source_qualification_exact=_seal(x.get('qualification'))==_seal(y.get('qualification')),
                             arms=rows))
    return dict(scope='same-seed technical repeat only; not independent qualification or new held denominator',
                source=SOURCE,seed=seed,original_seal=a,replay_seal=b,all_non_timing_exact=a==b,
                replay_physical_ticks=replay['physical_ticks'],measured_exactness=measured,
                panels=[dict(warm_ticks=p['warm_ticks'],status=p['status'],parent=p.get('parent'),
                  branch_spike_threshold=[dict(fraction=q['fraction'],status=q['status'],threshold=q.get('compare',{}).get('threshold'),
                    dose_parity=q.get('compare',{}).get('dose_parity')) for q in p.get('records',())]) for p in replay.get('panels',())])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('calibration',type=Path);p.add_argument('held',type=Path);p.add_argument('--seed',type=int,required=True,choices=HELD_SEEDS);a=p.parse_args()
    def read(path):return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())
    print(json.dumps(run(read(a.calibration),read(a.held),a.seed),allow_nan=False))
