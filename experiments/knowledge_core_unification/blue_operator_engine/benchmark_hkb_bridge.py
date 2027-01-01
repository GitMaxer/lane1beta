"""Existing HKB authority and epoch-cache timing under source revisions."""
import json,time,lzma
from pathlib import Path
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.example import packet,witness
from .engine import *
from .prepared import *
from .hkb_bridge import BoundOperatorReader
from .tensor_sketch import TensorSketch

def run(seed,n,width):
    rng=np.random.default_rng(seed)
    ids=tuple([f'l{i}' for i in range(n)]+[f'r{i}' for i in range(n)]+['held','ext'])
    b=KnowledgeBody('blue-hkb-'+str(seed),ids,{'give':('agent','patient')})
    for i in range(n):
        for j in range(2):
            b.write(witness(f's{i}-{j}',f'g{i}-{j}',event=f'e{i}',left=f'l{i}',right=f'r{i}'))
    fit=[packet(f'l{i}') for i in range(n//2)]
    cal=[packet(f'l{i}') for i in range(n//2,n)]
    op=TensorSketch.create(24,24,width//8,seed)
    bank=OperatorBank({}, {'pair':op})
    program=Program('pair',(Bind('object','relation','output','pair','dense'),),'output')
    f=KnowledgeFrame(rng.normal(size=64))
    # Arbitrary test matrices, deliberately no language/learning claim.
    pages=tuple(ZonePage(program,rng.normal(size=(width//8,3)),normalize_output=True) for _ in range(8))
    reader=PreparedResonator(bank,f,pages)
    ref=BoundOperatorReader(b,reader,fit,cal);opt=BoundOperatorReader(b,reader,fit,cal,cache_dependencies=True)
    records=[];g=np.zeros(8);g[[0,3,7]]=1/3
    for i in range(30):
        if i==12:
            for j in range(2):
                b.write(witness(f'ext-{j}',f'extg-{j}',event='ext',left='ext',right='held',context='evening',time=2))
        if i==24:
            b.write(witness('s0-0','g0-0',event='e0',left='l0',right='ext',revision=1),expected_prior=0)
        q=packet('l0' if i%2==0 else 'held')
        f=KnowledgeFrame(rng.normal(size=64))
        a={}
        for name,obj in ([('opt',opt),('ref',ref)] if i%2==0 else [('ref',ref),('opt',opt)]):
            t=time.perf_counter_ns();x=obj.read(q,f,g);a[name]=(x,(time.perf_counter_ns()-t)/1000)
        x,y=a['ref'][0],a['opt'][0]
        if x.hkb.evidence!=y.hkb.evidence or x.operator_status!=y.operator_status or (x.resonance is None)!=(y.resonance is None):raise AssertionError('authority or refusal mismatch')
        if x.resonance is not None and not np.array_equal(x.resonance.values,y.resonance.values):raise AssertionError('resonance mismatch')
        if i<24 and x.operator_status!='hypothesis':raise AssertionError('unexpected pre-revision refusal')
        if i>=24 and x.resonance is not None:raise AssertionError('stale operator not refused')
        records.append(dict(step=i,exact=True,status=x.operator_status,evidence=x.hkb.evidence.status,ref_us=a['ref'][1],opt_us=a['opt'][1]))
    return dict(seed=seed,n=n,width=width,records=records,ref_reads=ref.dependency_reads,opt_reads=opt.dependency_reads)

def main():
    rows=[run(s,n,w) for s in (13417,13421,13441) for n in (8,32) for w in (256,512)]
    Path(__file__).with_name('hkb_bridge_evidence.json.xz').write_bytes(lzma.compress(json.dumps(rows).encode()))
    for n in (8,32):
        for w in (256,512):
            g=[x for x in rows if x['n']==n and x['width']==w]
            r=[r for x in g for r in x['records'] if r['step']<24]
            print(n,w,'exact',len(r),'read_checks',sum(x['ref_reads']for x in g),sum(x['opt_reads']for x in g),
                  'median us',round(float(np.median([x['ref_us']for x in r])),2),round(float(np.median([x['opt_us']for x in r])),2))
if __name__=='__main__':main()
