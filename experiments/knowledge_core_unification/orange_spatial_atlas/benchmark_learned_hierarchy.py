"""A72 matched learned Euclidean/Poincare C64 on real OEWN direct FIT edges.

Source-positive links only; held links absent from FIT positives and not
used to filter negatives. Same seeds, batch order, negative candidates and
point payload across metrics. CAL selects checkpoint and loss step size.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.sparse.csgraph import shortest_path
from .benchmark_hierarchical_atlas import source,graph,sqdist,rank,PIN

EPOCHS=(1,3,6,12)
LRS=(.05,.15)

def split(seed,n,edges):
    rng=np.random.default_rng(seed)
    parents=defaultdict(list)
    for a,b in edges:parents[int(a)].append(int(b))
    eligible=sorted(a for a,ps in parents.items() if len(ps)>1);rng.shuffle(eligible)
    removed=[(a,int(rng.choice(parents[a])))for a in eligible]
    exclude=set(removed);fit=np.array([tuple(x)for x in edges if tuple(x)not in exclude])
    C=np.array(removed[:128]);H=np.array(removed[128:384])
    G=graph(fit,n)
    roots=np.flatnonzero(np.asarray(G.sum(1)).ravel()==0)
    depth=shortest_path(G.T,directed=True,indices=roots,unweighted=True).min(0)
    if not np.isfinite(depth).all():raise ValueError('unreachable FIT noun')
    return fit,C,H,G,depth

def batch_source(rng,fit,n,batch=768,k=8):
    keys=np.sort(fit[:,0]*n+fit[:,1])
    order=rng.permutation(len(fit))
    for pos in range(0,len(order),batch):
        pair=fit[order[pos:pos+batch]];p=pair[:,0]
        neg=rng.integers(0,n,(len(p),k),dtype=np.int64)
        while True:
            ask=p[:,None]*n+neg
            idx=np.minimum(np.searchsorted(keys,ask),len(keys)-1)
            bad=(keys[idx]==ask)|(neg==p[:,None])
            if not bad.any():break
            neg[bad]=rng.integers(0,n,int(bad.sum()),dtype=np.int64)
        yield p,np.concatenate((pair[:,1:2],neg),axis=1)

def distances(a,b,mode):
    d2=(a-b).square().sum(-1)
    if mode=='euclidean':return torch.sqrt(d2+1e-8)
    den=(1-a.square().sum(-1))*(1-b.square().sum(-1))
    # arcosh(1+x)=2 asinh(sqrt(x/2)); stable near coincidence.
    return 2*torch.asinh(torch.sqrt(d2/den.clamp_min(1e-7)+1e-8))

def sparse_step(emb,grad,lr,mode):
    g=grad.coalesce();ids=g.indices()[0];v=g.values()
    x=emb[ids]
    # Per-node norm clipping guards repeated high-degree observations.
    v=v/torch.maximum(torch.ones_like(v[:,:1]),v.norm(dim=1,keepdim=True)/8)
    if mode=='poincare':
        # Retraction RSGD. Factor two in step only matches origin first-order
        # Euclidean step (hyperbolic distance has slope two at origin).
        v=v*(1-x.square().sum(1,keepdim=True)).square()/2
    x=x-lr*v
    radius=.995 if mode=='poincare' else 10.
    x=x/torch.maximum(torch.ones_like(x[:,:1]),x.norm(dim=1,keepdim=True)/radius)
    emb[ids]=x

def full_dist(z,source,mode):
    d2=sqdist(z,source)
    if mode=='euclidean':return np.sqrt(d2)
    r=np.sum(z*z,axis=1)
    return 2*np.arcsinh(np.sqrt(d2/np.maximum((1-r[source])[:,None]*(1-r)[None,:],1e-7)))

def evaluate(z,samples,depth,mode,pen=None):
    D=full_dist(z,samples[:,0],mode);scale=np.median(D)
    if pen is not None:return rank(D,samples[:,0],samples[:,1],depth,pen,None)
    options=[]
    for f in (0.,.05,.2,1.):
        p=float(scale*f);r=rank(D,samples[:,0],samples[:,1],depth,p,None)
        options.append((r['mrr'],-f,p,r))
    return max(options,key=lambda x:(x[0],x[1]))

def train(seed,n,fit,C,H,depth,mode,lr):
    init=np.random.default_rng(seed+100).normal(0,.01,(n,64)).astype(np.float32)
    emb=torch.nn.Embedding.from_pretrained(torch.from_numpy(init.copy()),freeze=False,sparse=True)
    opt=None;hist=[];best=None
    for epoch in range(1,max(EPOCHS)+1):
        loss_sum=0.
        rng=np.random.default_rng(seed+1000*epoch)
        for p,q in batch_source(rng,fit,n):
            a=emb(torch.from_numpy(p))[:,None,:];b=emb(torch.from_numpy(q))
            logits=-distances(a,b,mode);loss=-torch.log_softmax(logits,dim=1)[:,0].sum()
            loss.backward();loss_sum+=float(loss.detach())
            with torch.no_grad():sparse_step(emb.weight,emb.weight.grad,lr,mode)
            emb.weight.grad=None
        if epoch in EPOCHS:
            z=emb.weight.detach().numpy();cal=evaluate(z,C,depth,mode)
            row=dict(epoch=epoch,loss=loss_sum/len(fit),cal=cal[3],penalty=cal[2])
            hist.append(row);print(seed,mode,lr,row,flush=True)
            if best is None or cal[:2]>best[0][:2]:
                best=(cal,z.copy(),epoch)
    cal,z,epoch=best
    return dict(mode=mode,lr=lr,history=hist,selected_epoch=epoch,penalty=cal[2],cal=cal[3],held=evaluate(z,H,depth,mode,cal[2]),held_distance_only=evaluate(z,H,depth,mode,0.),point_bytes=256)

def topo(G,C,H,dep):
    # Source graph diagnostic (NOT same-memory C): shortest undirected FIT
    # paths, common neighbors as tie-breaker, no hidden edges.
    U=(G+G.T).astype(np.int32)
    def score(pairs,pen):
        s=pairs[:,0];D=shortest_path(U,directed=False,indices=s,unweighted=True)
        common=(U[s]@U).toarray()
        d=D-.1*np.log1p(common)
        return rank(d,s,pairs[:,1],dep,pen,None)
    rows=[(score(C,p),p) for p in (0.,.05,.2,1.)]
    r,p=max(rows,key=lambda x:x[0]['mrr'])
    return dict(cal=r,penalty=p,held=score(H,p),scope='FIT graph source index; not a matched-memory embedding')

def run(seed,ids,edges):
    n=len(ids);fit,C,H,G,dep=split(seed,n,edges);rows=[]
    for mode in ('euclidean','poincare'):
        candidates=[train(seed,n,fit,C,H,dep,mode,lr) for lr in LRS]
        # All held scores are recorded for audit; selection uses CAL only.
        selected=max(range(len(candidates)),key=lambda i:candidates[i]['cal']['mrr'])
        rows.append(dict(mode=mode,selected=selected,candidates=candidates))
    return dict(seed=seed,n=n,fit_edges=len(fit),cal=len(C),held=len(H),results=rows,source_graph=topo(G,C,H,dep))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);ids,edges=source(a.xml);out=[]
    for seed in (12501,12502,12503):
        out.append(run(seed,ids,edges))
        Path(__file__).with_name('A72_RESULTS.json').write_text(json.dumps(dict(scope='Learned matched point payload and training schedule; actual OEWN FIT positives, unfiltered hidden-edge negatives; selected CAL only; no native or autonomous language claim',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',reference='https://arxiv.org/abs/1705.08039',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
