"""Fresh detached budget stress; compare preflight bounds with exact counter oracle."""
import json,lzma,time
from pathlib import Path
import numpy as np
from .engine import *
from .prepared import *
from .budgeted_engine import *
from .selector import OperatorSelector,Plan
from .work_budget import WorkBudget,BudgetExceeded
from .tensor_sketch import TensorSketch,TensorProductSketch

def run(seed):
    r=np.random.default_rng(seed)
    bank=OperatorBank({}, {'pair':TensorSketch.create(24,24,64,seed)},
                      {'multi':TensorProductSketch((24,24,16),64,seed+1)})
    progs={'local':Program('local',(),'object'),
           'pair':Program('pair',(Bind('object','relation','z','pair','event'),),'z'),
           'multi':Program('multi',(MultiBind(('object','relation','context'),'z','multi','event','support_cost'),),'z'),
           'dense':Program('dense',(Bind('object','relation','z','pair','dense'),),'z')}
    template=KnowledgeFrame(np.zeros(64))
    c={}
    for name,p in progs.items():
        w=r.normal(size=(24 if name=='local' else 64,4))
        c[name]=Candidate(PreparedResonator(bank,template,[ZonePage(p,w)]),[1.])
    s=OperatorSelector([Plan('local',1),Plan('pair',2),Plan('multi',3),Plan('dense',4)],seed=seed,sketch_dim=12)
    rows=[]
    # Static full-support quote is a safe fixed baseline.
    full=KnowledgeFrame(np.ones(64));static={n:p.prepared.quote(full,p.gate).products for n,p in c.items()}
    for sparsity in (0.,.5,.9,.98):
      for cap in (16,128,512,2048):
        for i in range(24):
            h=r.normal(size=64);h[r.random(64)<sparsity]=0;f=KnowledgeFrame(h)
            budget=WorkBudget({'products':cap})
            t=time.perf_counter_ns();a=route(s,f,c,budget,mode='adaptive',explore=False);dt=time.perf_counter_ns()-t
            # Offline diagnostic AFTER selected plan executed: actual
            # counters of all otherwise unexecuted alternatives.
            oracle={n:p.prepared.read(f,p.gate).costs.products for n,p in c.items()}
            admissible=[n for n in c if oracle[n]<=cap]
            static_ok=[n for n in c if static[n]<=cap]
            if any(n not in admissible for n in a.eligible):raise AssertionError('unsafe preflight')
            rows.append(dict(sparsity=sparsity,cap=cap,chosen=a.choice.name,eligible=list(a.eligible),oracle=admissible,static=static_ok,
                             bound={k:v.products for k,v in a.quotes.items()},actual=oracle,chosen_actual=a.resolution.costs.products,time_us=dt/1000))
    return dict(seed=seed,static=static,rows=rows)

def main():
    rows=[run(s)for s in (13513,13523,13537,13553)]
    Path(__file__).with_name('budgeted_engine_evidence.json.xz').write_bytes(lzma.compress(json.dumps(rows).encode()))
    allrows=[r for g in rows for r in g['rows']]
    for p in (0.,.5,.9,.98):
        g=[x for x in allrows if x['sparsity']==p]
        print(p,len(g),'eligible dynamic',sum(len(x['eligible'])for x in g),'oracle',sum(len(x['oracle'])for x in g),
              'static',sum(len(x['static'])for x in g),'chosen median us',round(float(np.median([x['time_us']for x in g])),2))
if __name__=='__main__':main()
