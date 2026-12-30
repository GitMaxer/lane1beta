"""Two-seed physical branch causal audit and exact unbound parent parity."""
import sys,importlib.util,json
from pathlib import Path
from hashlib import sha256
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
from ziwago.core.dendrite import DendriticTree
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile,CHANNELS
PARENT="2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523"
def parent(path):
    if sha256(Path(path).read_bytes()).hexdigest()!=PARENT:raise ValueError("unreviewed parent source")
    spec=importlib.util.spec_from_file_location("hmce2_original_tree",path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m.DendriticTree
def state(t):
    return {k:v.detach().clone() for k,v in vars(t).items() if isinstance(v,torch.Tensor) and not k.startswith("_branch_mask")}
def compare(a,b):
    x,y=state(a),state(b);return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
def call(t,x):
    return t.step(x,torch.zeros(1,t.n),apical_potential=torch.full((1,t.n),-60.))
def run(seed,old):
    g=torch.Generator().manual_seed(seed+7);xs=[torch.randn(1,64,generator=g)*.6 for _ in range(3)]
    p=old(16,64,seed=seed);n=DendriticTree(16,64,seed=seed);parity=[]
    for x in xs:
        a,b=call(p,x),call(n,x)
        # Native learning on the same resulting local physical state.
        err=torch.full((1,16),.15)
        p.learn(err,x,f_mod=.4);n.learn(err,x,f_mod=.4)
        parity.append(bool(torch.equal(a,b) and compare(p,n)))
    assert all(parity)
    rows=[]
    for i,name in enumerate(CHANNELS):
        scores=tuple(1. if j==i else 0. for j in range(7));pr=BranchProfile("a"*64,"b"*64,scores,tuple(s!=0 for s in scores))
        raw={}
        for m in ("stock","typed","sham","opposite"):
            t=DendriticTree(16,64,seed=seed)
            b=BranchBinding((t,),pr,mode=m,grant=True)
            with b.activate():
                for x in xs[:2]:call(t,x)
            raw[m]=b.receipts
        stock=raw["stock"][-1]
        deltas={m:[float(a-b) for a,b in zip(raw[m][-1]["drive"],stock["drive"])] for m in ("typed","sham","opposite")}
        assert abs(deltas["typed"][i])>1e-6
        assert all(x==0 for j,x in enumerate(raw["typed"][-1]["shift"]) if j!=i)
        if i==6:assert raw["typed"][0]["shift"]==[0.]*7
        rows.append(dict(channel=name,raw=raw,branch_drive_deltas=deltas,
            soma_delta={m:raw[m][-1]["somatic_mean"]-stock["somatic_mean"] for m in deltas}))
    return dict(seed=seed,parent_forward_and_learning_parity=parity,rows=rows)
if __name__=="__main__":
    torch.set_num_threads(1)
    o=parent(sys.argv[1])
    print(json.dumps(dict(parent_pin=PARENT,scope="Actual native DendriticTree with controlled afferents, not a full Flat language claim",
        seeds=[run(s,o) for s in (8311,8317)]),sort_keys=True,indent=2,allow_nan=False))
