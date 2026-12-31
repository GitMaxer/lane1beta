"""Actual HKB source tests for repeated reserve acquisition and axis stability."""
import argparse,json
from pathlib import Path
import numpy as np
from .fixture import design,source_fixture
from .signed_reserve import FIT,HELD
from . import reserved_frame as reserve,incremental_reserve as inc
from .factor_frame import NAMES,features
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave18_ca3_source_gate.gate import require

ALL=tuple((x,y,c) for c in range(3) for x in range(3) for y in range(3))

def query_groups(owner,C,source,pred):
    out=[]
    for c,Q in enumerate(C):
        samples=observations(owner,Q[0],FACETS,'fit');a=[]
        for q,s in zip(Q[0],samples,strict=True):
            x,y=(s.labels[FACETS.index(v)]for v in source.axes[:2]);
            if pred(x,y,c):a.append(q)
        require(bool(a),'independent stage context coverage');out.append(tuple(a))
    return tuple(out)

def genuine_rank_growth(seed,source,owner,C):
    fit=tuple(k for k in ALL if k[0]<2 and k[1]<2);initial=reserve.fit(source,fit,seed)
    Q1=query_groups(owner,C,source,lambda x,y,c:x==2 and y<2)
    Q2=query_groups(owner,C,source,lambda x,y,c:x<2 and y==2)
    Q3=query_groups(owner,C,source,lambda x,y,c:x==2 and y==2)
    # Radius is fixed before expansion; it is deliberately conservative, not
    # tuned from later witnesses. Equal prior vectors are required each stage.
    current=inc.start(source,initial,Q1,seed,bound=4.0);stages=[]
    initial_dim=sum(b.rank for b in initial.base.frame.blocks)+len(initial.base.radii)+1
    for i,Q in enumerate((Q2,Q3),2):
        previous=current;current=inc.extend(source,previous,Q,seed+i);old_exact=0;old_total=0;new_count=0;error=0.
        for k in ALL:
            _,a=inc.encode(source,previous,k);status,b=inc.encode(source,current,k)
            if a is not None:old_total+=1;old_exact+=int(b is not None and np.array_equal(a,b))
            elif b is not None:new_count+=1
            if b is not None:
                back=inc.inverse(source,current,b);true=dict(zip(NAMES,features(source,k),strict=True));error=max(error,max(float(np.max(abs(back[n]-true[n])))for n in back))
        require(old_exact==old_total,'genuine append-only old parity')
        if i==2:require(new_count>0 and current.added_rank>0,'new residual support')
        else:require(len(current.expanded.witnesses)>len(inc.geometry(previous).witnesses),'new evidence without refitting')
        stages.append(dict(stage=i,old_exact=old_exact,old_total=old_total,new=new_count,added_rank=current.added_rank,active_dims=initial_dim+sum(len(g.basis[0])for g in current.expanded.grown),inverse_max=error,witnesses=len(current.expanded.witnesses)))
    return stages

def audit(seed):
    _,source,_,_=design(seed);owner,C,_,_=source_fixture(seed+17000);require(owner.digest()==source.owner.digest(),'canonical source snap')
    # Stage 1 observes only off-diagonal signs. A fresh rebuild after adding
    # both signs flips the axis on the prior seeds (orientation noncanonical).
    initial=reserve.fit(source,FIT,seed)
    Q1=query_groups(owner,C,source,lambda x,y,c:(x,y,c)in HELD and x!=y)
    Q2=query_groups(owner,C,source,lambda x,y,c:(x,y,c)in HELD and x==y)
    g=inc.start(source,initial,Q1,seed);rebuilt=reserve.acquire(source,initial,tuple(a+b for a,b in zip(Q2,Q1)),seed)
    extended=inc.extend(source,g,Q2,seed);old=0;bad=0;max_drift=0.;inverse_max=0.
    for key in ALL:
        s,a=inc.encode(source,g,key);s,b=inc.encode(source,extended,key);s,c=reserve.encode(source,rebuilt,key)
        require(a is not None and b is not None and c is not None,'full same-span geometry')
        old+=int(np.array_equal(a,b));bad+=int(not np.array_equal(a,c));max_drift=max(max_drift,float(np.linalg.norm(a-c)))
        back=inc.inverse(source,extended,b);target=dict(zip(NAMES,features(source,key),strict=True));inverse_max=max(inverse_max,max(float(np.max(abs(back[n]-target[n])))for n in back))
    require(old==27 and extended.added_rank==0,'same-span lease must not alter any accepted coordinate')
    return dict(seed=seed,prior=g.digest(),extended=extended.digest(),old_exact=old,total=27,rebuild_changed=bad,rebuild_max_drift=max_drift,added_rank=extended.added_rank,inverse_max=inverse_max,first_witnesses=len(g.witnesses),final_witnesses=len(extended.expanded.witnesses),rank_growth=genuine_rank_growth(seed,source,owner,C),native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11303,11311]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in a.seeds:
        rows.append(audit(seed));a.out.write_text(json.dumps(rows,indent=2)+'\n');print(rows[-1],flush=True)
