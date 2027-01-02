"""Actual held accelerometer descriptors, intrinsic simplex vs coordinate boxes."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .triangular_facet_geometry import triangular_envelope,triangle_membership,triangle_allocation
from .interval_facet_geometry import quantized_envelope,envelope_membership,allocation
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex
from .mixed_geometry import mixed_membership
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((24501,24503,24509,24511,24517,24523),(1,3,6,8,11,12)):
        actors=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,actors[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8))
        for person in actors[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(4):
                qid,*rest=rng.choice(ids,17,replace=False);cid=rest[:12];anchor=rest[12:];q=z[qid];c=z[anchor[:2]]
                radii=np.sum((c-q)**2,axis=(1,2))+.01
                qx=(q@_SIMPLEX).ravel();raw=(z[anchor[2:]]@_SIMPLEX).reshape(2,-1)-qx
                A=raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-8)
                ac=A@qx;width=np.maximum(.02,.2*np.linalg.norm(raw,axis=1))
                reg=Region('external-accelerometer-chart',A,ac-width,ac+width,(SourcePin('MHEALTH',SOURCE_SHA),))
                x=z[cid];truth=[mixed_membership(reg,c,radii,v,mode='independent').state for v in x]
                relevance=np.linalg.norm(A.reshape(2,9,2),axis=-1).sum(0)+np.linalg.norm(c-q[None],axis=-1).sum(0)
                rank=np.argsort(-relevance,kind='stable')
                for budget in (27,54,108,216):
                    for mode in ('box','triangle'):
                        k=allocation(9,budget,rank,strategy='uniform')if mode=='box'else triangle_allocation(9,budget,rank)
                        row=summary.setdefault(f'{budget}/{mode}',dict(n=0,outside=0,inside=0,unknown=0,truth_outside=0,truth_inside=0,ms=0.,bits=int((3 if mode=='box'else 2)*k.sum()),by_seed={}))
                        sr=row['by_seed'].setdefault(str(seed),dict(n=0,outside=0,inside=0,unknown=0))
                        for v,t in zip(x,truth,strict=True):
                            start=perf_counter()
                            if mode=='box':e=quantized_envelope(v,k);d=envelope_membership(reg,c,radii,e)
                            else:e=triangular_envelope(v,k);d=triangle_membership(reg,c,radii,e)
                            dt=(perf_counter()-start)*1000
                            assert d.logical_bits<=budget and (d.state==0 or d.state==t),(seed,person,trial,budget,mode,d.state,t)
                            for rr in (row,sr):
                                rr['n']+=1;rr['outside']+=int(d.state==-1);rr['inside']+=int(d.state==1);rr['unknown']+=int(d.state==0)
                            row['truth_outside']+=int(t==-1);row['truth_inside']+=int(t==1);row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual held sensor descriptors; logical intrinsic-domain code bits only, not HKB or transport savings. Triangle 27 budget uses 26 bits.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
