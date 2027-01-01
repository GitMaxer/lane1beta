"""A73 learned typed C64: commuting phases vs local noncommuting rotors.
Independent source pair-group holdout removes both orientations and all
relation labels of each held unordered node pair. 32 floats/relation each.
Not a reproduction of RotatE/QuatE; unfiltered full-candidate ranks.
"""
import argparse,gzip,hashlib,json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from .benchmark_hierarchical_atlas import PIN,sqdist

def source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:raise ValueError('OEWN pin')
    nodes=set();edges=[]
    with gzip.open(path,'rb')as f:
        for ev,x in ET.iterparse(f,events=('end',)):
            if x.tag=='Synset':
                s=x.attrib['id'];nodes.add(s)
                edges.extend((s,y.attrib['relType'],y.attrib['target']) for y in x if y.tag=='SynsetRelation')
                x.clear()
            elif x.tag=='LexicalEntry':x.clear()
    ids=sorted(nodes);lut={v:i for i,v in enumerate(ids)}
    rels=sorted({r for a,r,b in edges if a in lut and b in lut})
    rt={r:i for i,r in enumerate(rels)}
    return ids,rels,np.array(sorted({(lut[a],rt[r],lut[b])for a,r,b in edges if a in lut and b in lut and a!=b}),np.int64)

def split(seed,n,edges):
    rng=np.random.default_rng(seed)
    pair=np.minimum(edges[:,0],edges[:,2])*n+np.maximum(edges[:,0],edges[:,2])
    keys=np.unique(pair);rng.shuffle(keys);test=set(keys[:len(keys)//10]);cal=set(keys[len(keys)//10:len(keys)//5])
    fitmask=np.array([k not in test and k not in cal for k in pair]);fit=edges[fitmask]
    active=np.unique(fit[:,[0,2]]);used=np.zeros(n,bool);used[active]=True
    # Holdouts only include already observed entities, not cold-start.
    C=edges[np.array([k in cal for k in pair])&used[edges[:,0]]&used[edges[:,2]]]
    H=edges[np.array([k in test for k in pair])&used[edges[:,0]]&used[edges[:,2]]]
    # Uniform relation-stratified sample, no target-aware selection.
    def sample(rows):
        return np.concatenate([r[rng.choice(len(r),min(64,len(r)),replace=False)] for t in np.unique(rows[:,1]) if len(r:=rows[rows[:,1]==t])])
    return fit,sample(C),sample(H),active,fitmask,test,cal

def transform(x,p,mode):
    if mode=='flat':
        # Fixed two-real-plane expansion, 32 trainable floats per relation.
        return x+torch.stack((p,p),dim=-1).flatten(-2)/np.sqrt(2)
    if mode=='phase':
        a,b=x.reshape(*x.shape[:-1],32,2).unbind(-1);c,s=p.cos(),p.sin()
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
    # 16 quaternions, composition of rotations in two fixed local planes.
    # q=exp(i*a)exp(j*b), then left Hamilton product q*x. No full Clifford.
    a,b=p.reshape(*p.shape[:-1],16,2).unbind(-1)
    ca,sa,cb,sb=a.cos(),a.sin(),b.cos(),b.sin()
    w,i,j,k=ca*cb,sa*cb,ca*sb,sa*sb
    u,v,y,z=x.reshape(*x.shape[:-1],16,4).unbind(-1)
    return torch.stack((w*u-i*v-j*y-k*z,w*v+i*u+j*z-k*y,w*y-i*z+j*u+k*v,w*z+i*y-j*v+k*u),dim=-1).flatten(-2)

def score(A,B,targets,active):
    # All actual FIT entities, no masking of other true endpoints.
    out=[];ranks=[]
    lookup=np.full(len(B),-1,int);lookup[active]=np.arange(len(active))
    for start in range(0,len(A),64):
        x=A[start:start+64];t=lookup[targets[start:start+64]]
        z=B[active];D=np.maximum((x*x).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*x@z.T,0.)
        y=D[np.arange(len(x)),t];r=(D<y[:,None]-1e-7).sum(1)+1;ties=(np.abs(D-y[:,None])<=1e-7).sum(1)
        ranks.extend(r+(ties-1)/2);out.extend((r==1)&(ties==1))
    ranks=np.asarray(ranks)
    return dict(n=len(A),mrr=float(np.mean(1/ranks)),top1=int(sum(out)),top10=int((ranks<=10).sum()),median_rank=float(np.median(ranks)))

def ordered_paths(seed,n,edges,fitmask,active):
    rng=np.random.default_rng(seed+703);adj=defaultdict(lambda:defaultdict(list));f=set(map(tuple,edges[fitmask]));used=set(active)
    for h,r,t in edges:
        if h in used and t in used:adj[int(h)][int(r)].append(int(t))
    records=[]
    sources=np.array(sorted(adj));rng.shuffle(sources)
    for h in sources:
        paths=defaultdict(dict)
        for r,ms in adj[int(h)].items():
            for m in ms:
                for s,ts in adj[m].items():
                    if r==s:continue
                    for t in ts:
                        if t==h:continue
                        key=(r,s);hidden=(int(h),r,m)not in f or (m,s,t)not in f
                        paths[key][t]=paths[key].get(t,False)or hidden
        for (r,s),a in paths.items():
            b=paths.get((s,r),{})
            if r>=s or len(a)!=1 or len(b)!=1:continue
            t,ha=next(iter(a.items()));u,hb=next(iter(b.items()))
            if t!=u:records.append((h,r,s,t,u,ha or hb))
        if len(records)>=1024:break
    return np.array(records[:1024],np.int64).reshape(-1,6)

def path_eval(z,p,mode,P,active):
    rows=[]
    for kind,subset in [('FIT_only',P[P[:,5]==0]),('contains_nonfit_edge',P[P[:,5]==1])]:
        if not len(subset):continue
        h,r,s,t,u,_=subset.T
        # Compose commuting transforms analytically, preventing FP32
        # roundoff from being misclassified as evidence of order.
        zd=z.double();pd=p.double()
        if mode in ('flat','phase'):
            x=transform(zd[h],pd[r]+pd[s],mode);y=x.clone()
        else:
            x=transform(transform(zd[h],pd[r],mode),pd[s],mode)
            y=transform(transform(zd[h],pd[s],mode),pd[r],mode)
        td=(x-zd[t]).square().sum(1)+(y-zd[u]).square().sum(1)
        sd=(x-zd[u]).square().sum(1)+(y-zd[t]).square().sum(1)
        gap=sd-td;tol=1e-10*torch.maximum(torch.ones_like(gap),torch.maximum(abs(td),abs(sd)))
        correct=int((gap>tol).sum());reverse=int((gap< -tol).sum());ties=len(h)-correct-reverse
        rows.append(dict(kind=kind,n=len(h),correct_order=correct,reversed=reverse,ties=ties,
            mean_noncommutativity=float((x-y).norm(dim=1).mean()),
            full_rank=score(torch.cat((x,y)).float().numpy(),z.numpy(),np.r_[t,u],active)))
    return rows

def train(seed,n,nrel,fit,C,H,active,P,mode):
    rng=np.random.default_rng(seed+13)
    # Same point parameters and initialization; trainable 32 floats/relation.
    z0=rng.normal(0,.1,(n,64)).astype(np.float32)
    p0=rng.normal(0,.1,(nrel,32)).astype(np.float32)
    emb=torch.nn.Embedding.from_pretrained(torch.from_numpy(z0.copy()),freeze=False,sparse=True)
    rel=torch.nn.Parameter(torch.from_numpy(p0.copy()))
    eopt=torch.optim.SparseAdam(emb.parameters(),lr=.025);ropt=torch.optim.Adam([rel],lr=.025)
    # Known FIT triples only: negative sampler excludes each observed same
    # (head,relation,tail), never filters hidden source facts.
    keys=np.sort((fit[:,0]*nrel+fit[:,1])*n+fit[:,2]);best=None;hist=[]
    for ep in range(1,9):
        rng=np.random.default_rng(seed+1009*ep);order=rng.permutation(len(fit));loss_sum=0.
        for start in range(0,len(order),768):
            h,r,t=fit[order[start:start+768]].T
            neg=rng.choice(active,(len(h),8))
            while True:
                k=(h[:,None]*nrel+r[:,None])*n+neg
                ix=np.minimum(np.searchsorted(keys,k),len(keys)-1);bad=keys[ix]==k
                if not bad.any():break
                neg[bad]=rng.choice(active,int(bad.sum()))
            q=np.concatenate((t[:,None],neg),axis=1)
            ht=emb(torch.from_numpy(h));rt=rel[torch.from_numpy(r)]
            x=transform(ht,rt,mode);y=emb(torch.from_numpy(q))
            logits=-((x[:,None]-y).square().sum(-1)+1e-8).sqrt()
            loss=-torch.log_softmax(logits,1)[:,0].mean()
            eopt.zero_grad();ropt.zero_grad();loss.backward();eopt.step();ropt.step()
            # Same entity radius cap; projection is independent of targets.
            with torch.no_grad():
                ix=torch.from_numpy(np.unique(np.r_[h,q.ravel()]));v=emb.weight[ix]
                emb.weight[ix]=v/torch.maximum(torch.ones_like(v[:,:1]),v.norm(dim=1,keepdim=True)/4)
            loss_sum+=float(loss.detach())*len(h)
        if ep in (1,2,4,8):
            with torch.no_grad():
                z=emb.weight.detach();p=rel.detach();h,r,t=C.T
                res=score(transform(z[h],p[r],mode).numpy(),z.numpy(),t,active)
                row=dict(epoch=ep,loss=loss_sum/len(fit),cal=res)
                hist.append(row);print(seed,mode,row,flush=True)
                if best is None or res['mrr']>best[0]:best=(res['mrr'],ep,z.clone(),p.clone())
    _,ep,z,p=best;h,r,t=H.T
    return dict(mode=mode,history=hist,selected_epoch=ep,held=score(transform(z[h],p[r],mode).numpy(),z.numpy(),t,active),paths=path_eval(z,p,mode,P,active),point_bytes=256,relation_bytes=128)

def run(seed,ids,rels,edges):
    fit,C,H,active,mask,_,_=split(seed,len(ids),edges)
    P=ordered_paths(seed,len(ids),edges,mask,active)
    return dict(seed=seed,n=len(ids),active=len(active),fit=len(fit),cal=len(C),held=len(H),path_pairs=len(P),path_with_nonfit=int(P[:,5].sum()),relations=rels,results=[train(seed,len(ids),len(rels),fit,C,H,active,P,m)for m in ('flat','phase','rotor')])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);ids,rels,edges=source(a.xml);out=[]
    for seed in (12601,12602,12603):
        out.append(run(seed,ids,rels,edges))
        Path(__file__).with_name('A73_RESULTS.json').write_text(json.dumps(dict(scope='Learned relation-specific C64 typed graph, unordered-pair group holdout, full seen-entity candidates, ordered unique two-hop paths; not semantic truth authority or native',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',references=['https://arxiv.org/abs/1902.10197','https://arxiv.org/abs/1904.10281'],rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
