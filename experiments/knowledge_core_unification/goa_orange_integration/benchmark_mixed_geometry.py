"""Actual MHEALTH descriptors; simulated absent candidate coordinates."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .mixed_geometry import mixed_membership
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX

def run(records,modes=('independent','separate','pair','dual')):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((23801,23813,23819,23827,23831,23833),(2,4,5,7,9,10)):
        actors=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,actors[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8))
        for person in actors[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(8):
                qid,*rest=rng.choice(ids,17,replace=False);cid=rest[:12];anchor=rest[12:];q=z[qid];c=z[anchor[:2]]
                radii=np.sum((c-q)**2,axis=(1,2))+.01
                qx=(q@_SIMPLEX).ravel();raw=(z[anchor[2:]]@_SIMPLEX).reshape(2,-1)-qx
                A=raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-8)
                ac=A@qx;width=np.maximum(.02,.2*np.linalg.norm(raw,axis=1))
                reg=Region('external-accelerometer-chart',A,ac-width,ac+width,(SourcePin('MHEALTH',SOURCE_SHA),))
                x=z[cid];truth=[mixed_membership(reg,c,radii,v,mode='independent').state for v in x]
                for name in ('random25','whole_device'):
                    mask=rng.random((12,9))<.25 if name=='random25' else np.zeros((12,9),bool)
                    if name=='whole_device':
                        for j,k in enumerate(rng.integers(3,size=12)):mask[j,k*3:(k+1)*3]=True
                    x=z[cid].copy();x[mask]=np.nan
                    for mode in modes:
                        row=summary.setdefault(name+'/'+mode,dict(n=0,outside=0,inside=0,unknown=0,full_outside=0,full_inside=0,mixed=0,pairs=0,dual_calls=0,proposal_evals=0,ms=0.,by_seed={}))
                        sr=row['by_seed'].setdefault(str(seed),dict(n=0,outside=0,inside=0,unknown=0,mixed=0))
                        for v,t in zip(x,truth,strict=True):
                            start=perf_counter();d=mixed_membership(reg,c,radii,v,mode=mode);dt=(perf_counter()-start)*1000
                            assert d.state==0 or d.state==t,(name,mode,seed,person,trial,d,t)
                            for rr in (row,sr):
                                rr['n']+=1;rr['outside']+=int(d.state==-1);rr['inside']+=int(d.state==1);rr['unknown']+=int(d.state==0);rr['mixed']+=int(d.method.startswith('mixed'))
                            row['full_outside']+=int(t==-1);row['full_inside']+=int(t==1);row['pairs']+=d.pair_checks;row['dual_calls']+=d.dual_calls;row['proposal_evals']+=d.proposal_evals;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual accelerometer descriptors, anchor-defined geometric constraints, simulated missing candidate coordinates; no semantic or HKB source authority, repeated held actor folds.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--pair-fast',action='store_true');a=p.parse_args()
    print(json.dumps(run(load(a.mhealth),('pair','pair_fast') if a.pair_fast else ('independent','separate','pair','dual')),indent=2))
