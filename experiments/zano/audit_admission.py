"""Reproducible CPU admission evidence for issue #17 (ZANO only).

Run with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
Timing is diagnostic, not a promotion gate or native speed claim.
"""
import json
import random
import statistics
import time
import torch

from adaptive_mesh import Mesh
from astrocytic_domains import Domain,step as glia
from causal_learning import Synapse,step_delayed,observe
from graph_chemistry import diffuse
from tensor_diffusion import Diffusion
from sparse_mesh import SparseMesh
from tensor_engine import Engine as Tensor
from unified_dynamics import Engine as Scalar

def fixture(n,seed,chem,metab):
    rng=random.Random(seed)
    w=[[0.]*n for _ in range(n)]
    d=[[1]*n for _ in range(n)]
    pre=[];post=[];delay=[];weight=[]
    for j in range(n):
        for i in range(n):
            d[j][i]=rng.randint(1,5)
            if i!=j and rng.random()<.12:
                w[j][i]=rng.uniform(-.35,.35)
                pre.append(i);post.append(j);delay.append(d[j][i]);weight.append(w[j][i])
    edges=[(i,i+1,rng.uniform(.05,.2)) for i in range(n-1)]
    x=torch.zeros(1,n,dtype=torch.float64)
    mesh=SparseMesh(n,torch.tensor(pre,dtype=torch.long),torch.tensor(post,dtype=torch.long),
                    torch.tensor(delay,dtype=torch.long),torch.tensor(weight,dtype=x.dtype))
    return Scalar(w,d,edges,chem,metab),Tensor(mesh,Diffusion(n,edges,dtype=x.dtype),x,chem,metab)

def drives(n,seed,steps):
    rng=random.Random(seed+10000)
    return [[0. if 100<=t<180 else rng.uniform(-.2,.9) for _ in range(n)] for t in range(steps)]

def audit():
    torch.set_num_threads(1)
    names=("x","energy","field","bound","available","memory")
    max_error={k:0. for k in names}; arms=0
    for seed in (97,101,103):
        for n in (8,16,32):
            for chem,metab in ((False,False),(True,False),(False,True),(True,True)):
                a,b=fixture(n,seed,chem,metab); arms+=1
                for d in drives(n,seed,300):
                    a.tick(d); b.tick(torch.tensor([d],dtype=torch.float64))
                    for k in names:
                        ref=torch.tensor(getattr(a,k),dtype=torch.float64)
                        delta=(ref-getattr(b,k)[0]).abs().max().item()
                        max_error[k]=max(max_error[k],delta)
    assert max(max_error.values())<1e-12
    # Graph exact exponential on an overlapping chain. Permutation invariance
    # and second-order convergence, not a global exact solver.
    L=torch.tensor([[-.5,.5,0.],[.5,-1.,.5],[0.,.5,-.5]],dtype=torch.float64)
    exact=torch.matrix_exp(L)@torch.tensor([1.,0.,0.],dtype=L.dtype)
    errors=[]
    for n in (1,2,4,8,16):
        edges=[(0,1,.5),(1,2,.5)]
        y=diffuse([1.,0.,0.],edges,1.,substeps=n)
        z=diffuse([1.,0.,0.],list(reversed(edges)),1.,substeps=n)
        assert y==z
        errors.append(dict(substeps=n,l2=float(torch.linalg.vector_norm(torch.tensor(y,dtype=L.dtype)-exact)),mass=sum(y)))
    assert all(a["l2"]/b["l2"]>3.8 for a,b in zip(errors,errors[1:]))
    glia_rows=[]
    for dt in (1,10,100):
        s=Domain()
        for _ in range(1000//dt):s=glia(s,.8,dt)
        glia_rows.append(dict(dt_ms=dt,**vars(s)))
    assert all({k:v for k,v in x.items() if k!="dt_ms"}=={k:v for k,v in glia_rows[0].items() if k!="dt_ms"} for x in glia_rows)
    s=step_delayed(Synapse(.2,.2),1.,1.,0.,0.)
    for _ in range(4):s=observe(s,0.,0.)
    delayed=dict(trace_fast=s.fast,trace_slow=s.slow,before=s.weight,
                 positive=step_delayed(s,0.,0.,1.,1.,lr=.1).weight,
                 negative=step_delayed(s,0.,0.,1.,-1.,lr=.1).weight,
                 trace_off=step_delayed(Synapse(s.weight,s.anchor),0.,0.,1.,1.,lr=.1).weight)
    assert delayed["positive"]>.2>delayed["negative"] and delayed["trace_off"]==.2
    rows=[]
    for budgeted in (False,True):
        m=Mesh(2,[(0,1,1,0.)]*600,lr=1.,budgeted=budgeted)
        m.history[0][0]=1.;m.energy[1]=.05
        m.tick([0.,0.],[0.,1.],1.)
        r=m.last_receipt
        rows.append(dict(budgeted=budgeted,charge=r["charge"][1],available=r["before_debit"][1],
                         budget=r["budget"][1],remaining=r["after_debit"][1],accepted=sum(v!=0 for v in m.w)))
    assert rows[0]["charge"]>rows[0]["available"] and rows[1]["charge"]<=rows[1]["budget"]
    timings=[]
    for n in (8,32,128):
        ds=drives(n,711,170)
        tt=torch.tensor(ds,dtype=torch.float64).unsqueeze(1)
        elapsed={"scalar":[],"tensor":[]}
        for rep in range(3):
            a,b=fixture(n,711,True,True)
            for i in range(10):a.tick(ds[i]);b.tick(tt[i])
            for name in (("scalar","tensor") if rep%2==0 else ("tensor","scalar")):
                start=time.perf_counter()
                if name=="scalar":
                    for d in ds[10:]:a.tick(d)
                else:
                    for d in tt[10:]:b.tick(d)
                elapsed[name].append((time.perf_counter()-start)*1000/160)
            assert max(abs(x-y) for x,y in zip(a.x,b.x[0].tolist()))<1e-12
        st,tn=statistics.median(elapsed["scalar"]),statistics.median(elapsed["tensor"])
        timings.append(dict(n=n,scalar_ms_per_tick=st,tensor_ms_per_tick=tn,scalar_over_tensor=st/tn))
    return dict(arms=arms,paired_ticks=arms*300,fp64_max_abs=max_error,graph_errors=errors,
                glia=glia_rows,delayed_credit=delayed,energy=rows,end_to_end_cpu=timings,
                scope="ZANO only; no native, GPU or generation evidence")

if __name__=="__main__":
    print(json.dumps(audit(),indent=2,allow_nan=False))
