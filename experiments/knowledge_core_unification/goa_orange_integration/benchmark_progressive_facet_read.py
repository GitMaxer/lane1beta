"""Actual held accelerometer descriptors, simulated progressive precision callback."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .interval_facet_geometry import quantized_envelope
from .progressive_facet_read import progressive_read
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex
from .mixed_geometry import mixed_membership
from .region import Region,SourcePin
from ..goa_orange.cross_space import _SIMPLEX

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((24301,24311,24319,24323,24329,24337),(2,4,5,7,9,10)):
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
                for policy in ('uniform','static','active'):
                    for v,t in zip(x,truth,strict=True):
                        read=lambda k:quantized_envelope(v,np.asarray(k,dtype=np.int64))
                        start=perf_counter();stages=progressive_read(read,reg,c,radii,budgets=(27,54,108),policy=policy);dt=(perf_counter()-start)*1000
                        for stage in stages:
                            assert stage.state==0 or stage.state==t
                            row=summary.setdefault(f'{stage.budget}/{policy}',dict(n=0,outside=0,inside=0,unknown=0,bits=0,callbacks=0,ms_max_budget=0.,by_seed={}))
                            sr=row['by_seed'].setdefault(str(seed),dict(n=0,outside=0,inside=0,unknown=0,bits=0,callbacks=0))
                            for rr in (row,sr):
                                rr['n']+=1;rr['outside']+=int(stage.state==-1);rr['inside']+=int(stage.state==1);rr['unknown']+=int(stage.state==0);rr['bits']+=stage.logical_bits;rr['callbacks']+=stage.callbacks
                            if stage.budget==108:row['ms_max_budget']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual held sensor descriptors, simulated exact prefix callbacks; logical coordinate budget and local CPU only, not HKB or native savings.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
