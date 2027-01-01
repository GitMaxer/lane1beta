"""Runtime facade on exact reconstructed actual HKB bridge logical reads.
No new physical ticks. Fixed recorded plan for parity, not a selection trial.
"""
import argparse,json,lzma,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .operator_runtime import *
from .query_session import PreparedSession,PreparedModelHandle
from .selector import OperatorSelector,Plan
from .engine import KnowledgeFrame
from .work_budget import WorkBudget
from .benchmark_query_session import build_reader
from .native_operator_bank import OperatorKernel
from ..blue_zone_activation import benchmark as base
from ..blue_zone_activation.geometry import Geometry
def sha(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def run(meta,assets):
    seed=meta['seed'];core=base.make_core(seed,assets);clock=int(core.chemistry.tick)
    try:rows,prov=base.corpus(core,seed,'conditional')
    finally:
        end=int(core.chemistry.tick);core.close()
    if clock!=end or prov['input_hash']!=meta['source_hash']:raise AssertionError('source extraction not exact')
    geo=Geometry(seed+12150);fr={tuple(r['key']):geo.frame(r['roles'],'factorized')for r in rows}
    kernel=OperatorKernel(geo,seed+278);models={};handles={}
    for s in ('A','B'):
      for plan in ('tensor','hybrid'):
        x=build_reader(kernel,s,plan,rows,fr);key=(s,plan)
        if str(key) not in meta['models']:continue
        model=PreparedModelHandle(x.prepared,0 if s=='A'else 1)
        if model.generation.content_digest!=meta['models'][str(key)]['generation_digest']:
            raise AssertionError('weighted prepared model not exact original')
        models[key]=x.prepared;handles[key]=model
    rng=np.random.default_rng(seed+41);records=[];runtimes={};registration={}
    for stage in ('A','B'):
        cand={p:h for (s,p),h in handles.items()if s==stage}
        fixed=OperatorSelector([Plan(p,1.)for p in cand],seed=seed)
        rt=AdaptiveOperatorRuntime(cand,fixed)
        t=time.perf_counter_ns();rt.full_support_quotes();registration[stage]=(time.perf_counter_ns()-t)/1000
        runtimes[stage]=rt
    for seq in meta['sequences']:
        stage,plan=seq['stage'],seq['plan'];key=(stage,plan)
        f=KnowledgeFrame(np.array(seq['frame_h']));cases=seq['analysis']['cases'];q=seq['prompt']
        # All eligible original plan types with same stage; first selector
        # declares fixed recorded plan, no oracle evaluation.
        candidates={p:h for (s,p),h in handles.items()if s==stage}
        prep=models[key];rt=runtimes[stage]
        timings={a:[]for a in ('prepared','session','runtime','lease','static_lease')};parity=0;hits=0;mc={}
        for rep in range(3):
          for method in rng.permutation(list(timings)):
            owner=object();epoch=object();t=time.perf_counter_ns()
            if method=='runtime':
                inst=rt.begin(owner,epoch,q,f,cases[0]['tick'],mode='fixed',fixed=plan,cache_bytes=96)
            elif method in ('lease','static_lease'):
                inst=rt.begin_lease(owner,epoch,q,f,cases[0]['tick'],WorkBudget({'products':10000000}),mode='fixed',fixed=plan,cache_bytes=96,full_support=method=='static_lease')
            elif method=='session':
                inst=PreparedSession(handles[key],owner,epoch,q,f,cases[0]['tick'],max_payload_bytes=96,cache_nodes=False)
            else:inst=None
            hit=0;cost=Cost()
            for row in cases:
                g=np.array(row['g']);tick=row['tick']
                if method=='prepared':out=prep.read(f,g,trace=False)
                elif method=='session':out=inst.read(owner,epoch,q,f,g,tick,handles[key].generation)
                elif method in ('lease','static_lease'):out=inst.read(owner,epoch,q,f,g,tick)
                else:out=inst.read(owner,epoch,q,f,{p:g for p in candidates},tick,WorkBudget({'products':10000000}),trace=False).resolution
                if sha(out.values)!=row['result_hash']:raise AssertionError('replayed full page response not exact')
                cost=cost+out.costs
            if inst is not None:
                if method=='runtime':hit=inst.quote_hits;inst.finish()
                elif method in ('lease','static_lease'):inst.finish()
                else:inst.close()
            timings[method].append((time.perf_counter_ns()-t)/1000)
            if rep==0:mc[method]=cost.__dict__
            if rep==0 and method=='runtime':hits=hit;parity=len(cases)
        records.append(dict(sequence=seq['sequence'],stage=stage,plan=plan,length=len(cases),quote_hits=hits,exact=parity,
                            latency_us=timings,costs=mc))
    return dict(seed=seed,records=records,registration_us=registration,added_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.loads(lzma.decompress(a.evidence.read_bytes()));rows=[run(x,a.assets)for x in d['owners']]
    a.out.write_bytes(lzma.compress(json.dumps(rows).encode()))
    for r in rows:
        rec=r['records'];n=sum(x['length']for x in rec)
        print(r['seed'],'exact',sum(x['exact']for x in rec),'quote hits',sum(x['quote_hits']for x in rec),
              'seq weighted timing us/access',{name:float(sum(np.median(x['latency_us'][name])for x in rec)/n)for name in ('prepared','session','runtime','lease','static_lease')})
if __name__=='__main__':main()
