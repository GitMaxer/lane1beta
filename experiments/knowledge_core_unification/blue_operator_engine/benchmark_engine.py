"""Measure exact common-prefix sharing across ZAP-selected pages."""
import json,time
from pathlib import Path
import numpy as np
from .engine import *
from .phasors import PhasePermutation
from .tensor_sketch import TensorSketch

def run(seed,sparsity,k):
    r=np.random.default_rng(seed)
    phase=PhasePermutation(r.permutation(12),r.uniform(-np.pi,np.pi,12))
    ops={'or':TensorSketch.create(24,24,64,seed),'orc':TensorSketch.create(64,16,64,seed+1)}
    b=OperatorBank({'phase':phase},ops)
    # Eight distinct memory pages, two common intermediate programs.
    pp=Program('pair',(Phase('object','a','phase'),Bind('a','relation','b','or')),'b')
    pt=Program('triple',pp.steps+(Bind('b','context','c','orc'),),'c')
    pages=[ZonePage(pp if i%2==0 else pt,r.normal(size=(64,8))) for i in range(8)]
    raw=r.normal(size=(96,64));raw[r.random(raw.shape)<sparsity]=0
    frames=[KnowledgeFrame(x) for x in raw]
    gates=[]
    for f in frames:
        gate=np.zeros(8);ix=r.choice(8,k,replace=False);gate[ix]=1/k;gates.append(gate)
    records=[]
    for index,(f,g) in enumerate(zip(frames,gates)):
        l=[]
        # Alternate order to avoid systematic warmup effects.
        for share in ([True,False] if index%2==0 else [False,True]):
            t=time.perf_counter_ns();x=resonate(b,f,pages,g,share=share);ms=(time.perf_counter_ns()-t)/1e3
            l.append((share,x,ms))
        a,z=sorted(l,key=lambda x:not x[0])
        if not np.array_equal(a[1].values,z[1].values):raise AssertionError('sharing altered result')
        records.append(dict(shared=a[1].costs.__dict__,independent=z[1].costs.__dict__,
                            shared_us=a[2],independent_us=z[2],exact=True))
    return dict(seed=seed,sparsity=sparsity,k=k,rows=records)

def main():
    rows=[run(s,p,k) for s in (12281,12289,12293,12301) for p in (0.,.75,.95) for k in (1,3,8)]
    path=Path(__file__).with_name('engine_evidence.json');path.write_text(json.dumps(rows,indent=2)+'\n')
    for p in (0.,.75,.95):
        for k in (1,3,8):
            groups=[r for g in rows if g['sparsity']==p and g['k']==k for r in g['rows']]
            a=sum(r['shared']['products'] for r in groups);z=sum(r['independent']['products'] for r in groups)
            print(p,k,len(groups),'products',a,z, 'cpu med us',round(float(np.median([r['shared_us'] for r in groups])),2),round(float(np.median([r['independent_us'] for r in groups])),2))
if __name__=='__main__':main()
