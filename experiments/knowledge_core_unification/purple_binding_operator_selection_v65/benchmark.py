"""Secondary component benchmark, actual D64 frame source set; no model timing."""
import argparse,json,statistics,time,platform
from pathlib import Path
import numpy as np
import torch
from operators import *
from run import load,book_for,make_keys,cleanup,PANELS


def timed(prepared,panel,mode):
    n=0
    for s,frames,book,data,index,keys_by_panel in prepared:
        keys=keys_by_panel[panel]
        for _,_,frame in frames:
            vals=[data[t]for t in frame]
            c=np.sum(np.stack([bind(mode,x,keys[j],j)for j,x in enumerate(vals)]),axis=0,dtype=np.float32)
            n+=sum(cleanup(adjoint(mode,c,keys[j],j),book,index[t])[0]for j,t in enumerate(frame))
    return n


def bench(enc,cases):
    ready=[]
    for s,e in enc.items():
        spans,sources,book,hashes=book_for(e,cases[s]);data={t:sources[t][2]for t in spans}
        ready.append((s,cases[s],book,data,{t:i for i,t in enumerate(spans)},{p:make_keys(e,s,p)for p in PANELS}))
    out={'scope':'secondary actual-source detached D64 L4 bind+4 adjoints and whole 19-candidate cleanup, 120 frame rows per repetition; prebuild shared native source vectors and role keys; QR and VTB matrix computed per call, no cache; shared CPU workload can vary; not native system speed',
         'numpy':np.__version__,'torch':torch.__version__,'python':platform.python_version(),'warmups_per_arm':3,'repetitions_per_arm':7,'panels':{}}
    for panel in PANELS:
        times={m:[]for m in ARMS};counts={m:[]for m in ARMS}
        for i in range(10):
            rot=i%len(ARMS)
            for m in ARMS[rot:]+ARMS[:rot]:
                t=time.perf_counter_ns();n=timed(ready,panel,m);d=(time.perf_counter_ns()-t)/1e9
                counts[m].append(n)
                if i>=3:times[m].append(d)
        require(all(len(set(v))==1 for v in counts.values()),'timed repeat outcome parity')
        out['panels'][panel]={m:{'correct_roles_480':counts[m][0],'all':v,'min':min(v),'median':statistics.median(v),'max':max(v)}for m,v in times.items()}
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();enc,cases=load(a.archive,a.assets);a.out.write_text(json.dumps(bench(enc,cases),indent=2,sort_keys=True)+'\n')
