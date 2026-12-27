"""CPU isolated dendrite microbenchmark, baseline and candidate paths as arguments.
Run only as script; paths must contain ziwago/core/dendrite.py. No G3 claim.
"""
import importlib.util,sys,time,statistics,json,torch
from pathlib import Path

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module.DendriticTree

if __name__ == '__main__':
    base=load('base_dendrite',Path(sys.argv[1])/'ziwago/core/dendrite.py')
    new=load('new_dendrite',Path(sys.argv[2])/'ziwago/core/dendrite.py')
    torch.set_num_threads(2); g=torch.Generator().manual_seed(7)
    rows=[]
    for b in (1,8):
        a,c,strict=base(1024,384,seed=5),new(1024,384,seed=5),new(1024,384,seed=5)
        strict.strict_event_integrity=True
        x=torch.randn(b,384,generator=g); s=(torch.rand(b,1024,generator=g)<.1).float(); p=torch.ones(b,1024)*-60
        for t in (a,c,strict):
            t.reset_state(b)
            for _ in range(25):t.step(x,s,p)
        m=[[],[],[]]
        for i in range(12):
            for idx in ((i%3,(i+1)%3,(i+2)%3) if i%2==0 else ((i+2)%3,(i+1)%3,i%3)):
                t=(a,c,strict)[idx];start=time.perf_counter()
                for _ in range(100):t.step(x,s,p)
                m[idx].append((time.perf_counter()-start)*10) # ms / 100 steps
        assert all(torch.equal(a.branch_v,t.branch_v) and torch.equal(a.plateau,t.plateau) for t in (c,strict))
        rows.append(dict(batch=b,base_ms=statistics.median(m[0]),default_ms=statistics.median(m[1]),strict_ms=statistics.median(m[2]),base_samples=m[0],default_samples=m[1],strict_samples=m[2]))
    print(json.dumps(rows))
