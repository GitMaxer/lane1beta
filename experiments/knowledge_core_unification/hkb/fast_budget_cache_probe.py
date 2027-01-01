"""Layout-only cache pressure controls; identical source-independent signatures."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import json,sys,resource
import numpy as np
from .superposition import Slot
from .contract import encode
from .fast_budget_pages import LayoutCache,allocate_fast
from .budget_pages import _bucket


def groups(seed,n):
    rng=np.random.default_rng(seed);grouped={}
    for i in range(n):
        if i<n//2:count=[1,2,3,4,6,8][i%6];scope='dominant';context='hub' if i<n//3 else f'rare-{i}'
        else:count=[2,5,12,24,32,48,64][i%7];scope=f'group-{(i-n//2)//24:03}';context=f'ctx-{i%5}'
        mask=sum(1<<int(j) for j in rng.choice(64,count,replace=False));s=Slot((scope,context,7,'sense','agent',f'node-{i:04}','patient'),mask,'0'*64)
        grouped.setdefault(_bucket(s),[]).append(s)
    return grouped


def digest(plan):return sha256(encode([(c.width,c.mode,c.cost,c.work,[(s.key,s.mask) for s in c.slots]) for c in plan])).hexdigest()


def run(seed,cap,columns,decisions,digest_keys):
    g=groups(seed,100);cache=LayoutCache('layout-only',seed,column_budget=columns,decision_budget=decisions,digest_keys=digest_keys)
    t=perf_counter();cold=allocate_fast(g,seed,cap,cache=cache);cold_s=perf_counter()-t
    x=dict(cold_seconds=cold_s,cold_digest=digest(cold),cold_cost=sum(c.cost for c in cold),cold_cache=cache.accounting())
    extra=Slot(('dominant','new-context',7,'sense','agent','new-node','patient'),(1<<7)-1,'1'*64)
    changed={k:list(v) for k,v in g.items()};changed[_bucket(extra)].append(extra)
    t=perf_counter();warm=allocate_fast(changed,seed,cap,cache=cache);warm_s=perf_counter()-t
    return x|dict(warm_seconds=warm_s,warm_digest=digest(warm),warm_cost=sum(c.cost for c in warm),warm_cache=cache.accounting(),column_cap=columns,decision_cap=decisions,process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    seed=20501;cap=130000;labels={'none':(0,0,True),'small':(2<<20,256<<10,True),'default':(8<<20,1<<20,True),'full':(8<<20,4<<20,False)}
    label=sys.argv[1];r=run(seed,cap,*labels[label]);Path(__file__).with_name(f'fast_cache_{label}.json').write_text(json.dumps(r,indent=2)+'\n')
    print(label,r['cold_seconds'],r['warm_seconds'],r['cold_cost'],r['warm_cost'],r['cold_digest'][:12],r['warm_digest'][:12],r['process_maxrss_kib'],flush=True)
