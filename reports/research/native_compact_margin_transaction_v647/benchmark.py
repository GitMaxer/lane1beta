"""Actual captured geometry with deterministic random W, exact component receipt parity."""
import argparse,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
from tools.probes.deep_research.native_compact_margin_transaction import CompactMarginTransaction

def run(X,vocab,seed,repeat):
    rng=torch.Generator().manual_seed(seed)
    W=torch.randn(X.shape[1],vocab,generator=rng)*.01
    y=torch.randint(0,vocab,(len(X),),generator=rng,dtype=torch.long);y[::3]=0
    cols=sorted(set([0]+[int(x) for x in y[1::4].tolist()]))
    ds=[{c:torch.randn(X.shape[1],generator=rng,dtype=torch.double)*.001 for c in cols} for _ in range(3)]
    rad={c:float(W[:,c].double().norm())*1.25 for c in cols}
    A=W.clone();B=W.clone();a=CoupledMarginGuard(A,X,y,0);b=CompactMarginTransaction(B,X,y,0)
    for d in ds:
        assert a.apply(A,d,rad)==b.apply(B,d,rad)
        assert torch.equal(A,B) and torch.equal(a.scores,b.scores)
    assert a.check(A)==b.check(B)
    timings={"full":[],"compact":[]}
    def arm(cls):
        w=W.clone();g=cls(w,X,y,0);t=time.perf_counter()
        for d in ds:g.apply(w,d,rad)
        elapsed=time.perf_counter()-t
        assert torch.equal(w,A) and g.check(w)==a.check(A)
        return elapsed
    for i in range(repeat):
        for name,cls in (("full",CoupledMarginGuard),("compact",CompactMarginTransaction))[::(-1 if i%2 else 1)]:
            timings[name].append(arm(cls))
    med={k:statistics.median(v) for k,v in timings.items()}
    return dict(seed=seed,rows=len(X),dimension=X.shape[1],vocab=vocab,touched=len(cols),visits=len(ds),repeat=repeat,
        exact_receipt_cache_W_parity=True,seconds=med,speedup=med["full"]/med["compact"],
        full_clone_bytes=a.scores.numel()*a.scores.element_size(),
        compact_block_bytes=len(X)*min(vocab,2048)*a.scores.element_size(),
        rollback_touched_bytes=len(X)*len(cols)*a.scores.element_size())
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--repeat",type=int,default=5);a=p.parse_args()
    torch.set_num_threads(1)
    src=ROOT/"reports/research/native_scope_role_crossover_v639/seed-6297-wide.npz"
    with np.load(src) as f:X=torch.from_numpy(f["x"]).float()
    r=[run(X,v,s,a.repeat) for v in (1024,50257) for s in (6471,6473)]
    a.out.write_text(json.dumps(dict(source=str(src.relative_to(ROOT)),actual_rows=True,random_weights=True,results=r),indent=2))
    print(json.dumps(r),flush=True)
if __name__=="__main__":main()
