"""Reproduce synthetic resident bank and replay need/coverage receipt checks."""
from __future__ import annotations
import argparse,gzip,json
from pathlib import Path
import math
import numpy as np
import torch

from tools.probes.cam_native_phase19 import fixture,score
from ziwago.research.cam_chronological_replay import chronological_windows
from ziwago.organism.trainer_handoff import data_sha256


def audit(f):
    h,_,schedule,pairs=fixture(f['seed'],f['order'])
    if data_sha256(h.episodes)!=f['bank_sha256'] or score(h,pairs)!=f['before']:
        raise ValueError('Synthetic original bank/score mismatch')
    visits=[0]*len(schedule)
    for i,w in enumerate(f['windows']):
        _,errs,_,interleaved,probs,k=h._prepare_swr_replay(True)
        if f['arm']!='native':
            r=f['scoped_selection'][i]
            expected=chronological_windows(f['chronology'],errs,k,'auto')
            if not np.allclose(probs.numpy(),r['native_probability'],atol=1e-8,rtol=0.):
                raise ValueError('Native seed priority provenance mismatch')
            coverage=[sum(visits[j] for j in idx)/max(1,len(idx)) for _,idx in expected]
            need=[]
            for step,ids in expected:
                d=[]
                for a,b in zip(ids,ids[1:]):
                    earlier,later=(a,b) if step==1 else (b,a)
                    x=h.episodes[earlier][2].mean(0);y=h.episodes[later][2].mean(0)
                    d.append(float(((h.ca3_predict_next(x)>0)!=(y>0)).float().mean()))
                need.append(sum(d)/len(d) if d else 0.)
            p=probs.clone()
            if f['arm'] in ('balanced','utility'):
                p=p/(1.+torch.tensor(coverage,dtype=p.dtype))
                if f['arm']=='utility':p=p*(.25+.75*torch.tensor(need,dtype=p.dtype))
                p=p/p.sum()
            if (not np.allclose(coverage,r['coverage'],atol=1e-12,rtol=0.) or not np.allclose(p.numpy(),r['selected_probability'],atol=1e-8,rtol=0.)
                or (f['arm']=='utility' and not np.allclose(need,r['observed_need'],atol=1e-12,rtol=0.))
                or expected[r['seed']]!=(r['step_dir'],r['indices']) or r['indices']!=w['indices']
                or r['visits_before']!=[visits[j] for j in r['indices']] or r['native_rng_draws']!=1):
                raise ValueError('Actual replay selection cannot be reproduced from receipt')
            for j in r['indices']:visits[j]+=1
        if interleaved:h.interleaved_replays+=1
        before=h.w_ca3_seq.clone()
        for earlier,later in w['proved_edges']:
            c0=h.episodes[earlier][2].mean(0);c1=h.episodes[later][2].mean(0)
            dw=torch.outer(c1,c0)/max(1.,float(c1.sum()));dw.fill_diagonal_(0.)
            h.w_ca3_seq=(h.w_ca3_seq+.03*dw).clamp(-1.,1.)
        if not math.isclose(float((h.w_ca3_seq-before).norm()),w['sequence_delta_norm'],abs_tol=1e-10,rel_tol=0.):
            raise ValueError('Sequence mutation norm cannot be reproduced')
    if score(h,pairs)!=f['after'] or not math.isclose(float(h.w_ca3_seq.norm()),f['sequence_norm'],abs_tol=1e-10,rel_tol=0.):
        raise ValueError('Sequence outcomes cannot be reproduced')
    return dict(seed=f['seed'],order=f['order'],arm=f['arm'],cycles=len(f['windows']),proven=f['actual_proven_transitions'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    out=[audit(x) for x in raw['fixtures']]
    with a.out.open('x') as f:json.dump(dict(status='REPLAY_PRIORITY_SEQUENCE_RECEIPTS_RECHECKED',fixtures=out,release_permitted=False),f,indent=2,allow_nan=False)
    print(len(out),sum(x['cycles'] for x in out),sum(x['proven'] for x in out))
if __name__=='__main__':main()
