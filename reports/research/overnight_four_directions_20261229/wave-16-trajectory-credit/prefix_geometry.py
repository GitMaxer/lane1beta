"""Detached actual native token embeddings, not physical ticks or semantic mastery."""
import argparse,itertools,json,collections
from pathlib import Path
import torch
from control import setup
from prefix_role import ordered_prefix
from probe import clock,sha
def evaluate(a):
    rows=[]
    for seed,words in ((183,('north','south','east')),(184,('left','right','center'))):
        o,c=setup(a,seed);assert clock(c)==0
        ids=[c.encode_text(x)[0] for x in words];vec=[c.get_vec64(i).detach().clone() for i in ids]
        seqs=[p for n in range(1,5) for p in itertools.product(range(3),repeat=n)]
        codes={};native={}
        for p in seqs:
            v=[vec[i] for i in p];codes[p]=ordered_prefix(v,v[-1]);native[p]=v[-1]
        unique=len(set(sha(x) for x in codes.values()));un=len(set(sha(x) for x in native.values()))
        q=torch.stack([torch.nn.functional.normalize(v,dim=0) for v in codes.values()]);g=q@q.T;g.fill_diagonal_(-1)
        ix=int(g.argmax());i,j=divmod(ix,len(q))
        rows.append(dict(seed=seed,n=len(seqs),last_only_unique=un,ordered_unique=unique,max_other=float(g.max()),closest=[seqs[i],seqs[j]],exact_collisions=len(seqs)-unique))
    (a.dir/'prefix_geometry.json').write_text(json.dumps(dict(runs=rows,physical_ticks=0),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);evaluate(a)
