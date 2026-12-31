"""Actual row transaction benchmarking with identical Walsh outputs; compare
naive cache, direct batch, and amortized validation. No new native ticks."""
import argparse,json,itertools
from pathlib import Path
from statistics import median
import numpy as np
from dataclasses import replace
from .wave23_actual_path_geometry import require
from .wave23_walsh_path import parameters
from .wave23_walsh_batch import compile_bank,cached,direct,dense_batch
from .wave23_walsh_transaction import project_sequences
from .audit_wave23_walsh_batch import measure

def audit(d,seed=11983):
    B=d['repair_bank'];tab={int(k):np.asarray(v,float)for k,v in B['bank'].items()};classes={int(i):int(w['state'])if 'state'in w else int(np.argmax(w['posterior']))for i,w in B['witnesses'].items()if int(i)in tab}
    owner=d['frozen_pin'];pin=d['source']['source_pins'][0]
    rows=tuple((i,B['witnesses'][str(i)]['pole_sha'],tuple(v))for i,v in tab.items());P=parameters(seed);pairs=tuple((i,j)for i,j in itertools.permutations(sorted(tab),2)if classes[i]!=classes[j])
    bank=compile_bank(rows,source_pin=pin,physical_owner=owner,seed=seed);out=[]
    # Fresh deterministic source-only bundle sequence; identical operations
    # delivered as separate queries versus one validated transaction.
    for n_bundles in (1,8,32,64):
        bundles=tuple(tuple(pairs[(l*16+i)%len(pairs)]for i in range(16))for l in range(n_bundles))
        matrices=[(np.stack([tab[i]for i,j in q]),np.stack([tab[j]for i,j in q]))for q in bundles]
        allx=np.concatenate([x for x,y in matrices]);ally=np.concatenate([y for x,y in matrices])
        a=lambda:tuple(cached(bank,q,source_pin=pin,physical_owner=owner)for q in bundles)
        b=lambda:tuple(direct(x,y,P[3][0])for x,y in matrices)
        c=lambda:project_sequences(bank,bundles,source_pin=pin,physical_owner=owner)
        z=lambda:direct(allx,ally,P[3][0])
        x,y,v=a(),b(),c();ref=np.concatenate(y);delta=max(float(np.max(abs(np.concatenate(x)-ref))),float(np.max(abs(np.concatenate(v)-ref))),float(np.max(abs(z()-ref))))
        require(delta<1e-12,'identical batched/direct/per-request Walsh path')
        ta,tb,tc,tz=(measure(f,5)for f in(a,b,c,z))
        out.append(dict(bundles=n_bundles,pairs=n_bundles*16,delta=delta,per_request_cache_s=ta,direct_each_s=tb,transaction_s=tc,direct_merged_s=tz,cache_to_transaction=ta/tc,direct_each_to_transaction=tb/tc,direct_merged_to_transaction=tz/tc))
    negative=[]
    for b,sp,qs in ((bank,'f'*64,(pairs[:16],)),(replace(bank,rows=bank.rows[::-1]),pin,(pairs[:16],)),(bank,pin,(((999999,0),),))):
        try:project_sequences(b,qs,source_pin=sp,physical_owner=owner);negative.append(False)
        except ValueError:negative.append(True)
    require(all(negative),'transaction stale/forged/foreign refusal')
    return dict(owner=d['seed'],timings=out,negative_refused=sum(negative))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    R=[audit(json.loads(f.read_text()))for f in a.receipts];a.out.write_text(json.dumps(R,indent=2,allow_nan=False))
