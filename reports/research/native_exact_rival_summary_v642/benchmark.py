"""Actual captured row geometry with deterministic randomized W, not native rollout."""
import argparse,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_exact_rival_summary import ExactRivalSummary

def run(features,vocab,seed,repeat):
    rng=torch.Generator().manual_seed(seed)
    W=torch.randn(features.shape[1],vocab,generator=rng)*.01
    y=torch.randint(0,vocab,(len(features),),generator=rng,dtype=torch.long)
    y[::3]=0
    g=CoupledMarginGuard(W,features,y,0)
    cols=sorted(set([0]+[int(x) for x in y[1::4].tolist()]))
    d=[torch.randn((len(features),len(cols)),generator=rng,dtype=torch.float64)*.1 for _ in range(3)]
    def full():
        result=[]
        for ds in d:
            scale=g._margin_scale(cols,ds)
            after=g.scores.clone();after[:,cols]=g.scores[:,cols]+scale*ds
            result.append((scale,g._shortfalls(after)))
        return result
    def compact():
        s=ExactRivalSummary(g,cols,block=2048)
        return [(scale,s.rounded_shortfalls(s.touched+scale*ds))
                for ds in d for scale in [s.margin_scale(ds)]]
    assert full()==compact()
    timings={"full":[],"compact":[]}
    for i in range(repeat):
        for name,f in (("full",full),("compact",compact))[::(-1 if i%2 else 1)]:
            t=time.perf_counter();r=f();timings[name].append(time.perf_counter()-t)
            assert all(max(v[1])<=g.tol for v in r)
    med={k:statistics.median(v) for k,v in timings.items()}
    return dict(seed=seed,rows=len(features),dimension=features.shape[1],vocab=vocab,touched=len(cols),
        candidates=3,repeats=repeat,exact_parity=True,seconds=med,speedup=med["full"]/med["compact"],
        full_clone_bytes=g.scores.numel()*g.scores.element_size(),
        compact_block_bytes=len(features)*min(vocab,2048)*g.scores.element_size(),
        compact_summary_tensor_bytes=len(features)*(len(cols)+3)*g.scores.element_size())

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--repeat",type=int,default=5);a=p.parse_args()
    torch.set_num_threads(1)
    src=ROOT/"reports/research/native_scope_role_crossover_v639/seed-6297-wide.npz"
    with np.load(src) as f:
        print(f.files,flush=True)
        X=torch.from_numpy(f["x"]).float()
    r=[run(X,v,s,a.repeat) for v in (1024,50257) for s in (6411,6413)]
    a.out.write_text(json.dumps(dict(source=str(src.relative_to(ROOT)),actual_rows=True,random_weights=True,results=r),indent=2))
    print(json.dumps(r),flush=True)
if __name__=="__main__":main()
