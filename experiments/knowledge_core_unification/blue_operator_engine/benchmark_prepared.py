"""Fresh independent source benchmark: compiled DAG vs dynamic sparse reader."""
import json,time
from pathlib import Path
import numpy as np
from .engine import *
from .prepared import *
from .phasors import PhasePermutation
from .tensor_sketch import TensorSketch

def run(seed,sparsity,k):
    r=np.random.default_rng(seed)
    phase=PhasePermutation(r.permutation(12),r.uniform(-np.pi,np.pi,12))
    ops={'or':TensorSketch.create(24,24,64,seed),'orc':TensorSketch.create(64,16,64,seed+1)}
    b=OperatorBank({'phase':phase},ops)
    pp=Program('pair',(Phase('object','a','phase'),Bind('a','relation','b','or','dense')),'b')
    pt=Program('triple',pp.steps+(Bind('b','context','c','orc','dense'),),'c')
    pages=[ZonePage(pp if i%2==0 else pt,r.normal(size=(64,8))) for i in range(8)]
    raw=r.normal(size=(64,64));raw[r.random(raw.shape)<sparsity]=0
    frames=[KnowledgeFrame(x) for x in raw];prep=PreparedResonator(b,frames[0],pages)
    records=[]
    for index,f in enumerate(frames):
        gate=np.zeros(8);ix=r.choice(8,k,replace=False);gate[ix]=1/k
        calls=[('shared',lambda:resonate(b,f,pages,gate)),('prepared',lambda:prep.read(f,gate)),('prepared_no_trace',lambda:prep.read(f,gate,trace=False))]
        calls=calls[index%3:]+calls[:index%3];vals={}
        for name,fn in calls:
            t=time.perf_counter_ns();x=fn();ms=(time.perf_counter_ns()-t)/1e3
            vals[name]=(x,ms)
        y=vals['shared'][0]
        for name in ['prepared','prepared_no_trace']:
            z=vals[name][0]
            if not np.array_equal(y.values,z.values) or y.costs.products!=z.costs.products:raise AssertionError('compiled result/cost parity lost')
        records.append(dict(times_us={name:v[1] for name,v in vals.items()},exact=True,phase_channels=y.costs.phase_channels,products=y.costs.products,memory_macs=y.costs.memory_macs))
    return dict(seed=seed,sparsity=sparsity,k=k,compiled_array_bytes=prep.compiled_array_bytes,nodes=prep.node_count,rows=records)

def main():
    rows=[run(s,p,k) for s in (12323,12329,12343,12347) for p in (0.,.75,.95) for k in (1,3,8)]
    Path(__file__).with_name('prepared_evidence.json').write_text(json.dumps(rows,indent=2)+'\n')
    for p in (0.,.75,.95):
        for k in (1,3,8):
            groups=[r for g in rows if g['sparsity']==p and g['k']==k for r in g['rows']]
            print(p,k,len(groups),{name:round(float(np.median([r['times_us'][name] for r in groups])),2) for name in groups[0]['times_us']})
if __name__=='__main__':main()
