"""A70 independent lexical hierarchy geometry from OEWN noun graph.
FIT-only topology after removal of direct hypernym edges, no held edge in
landmark distances. Explicit hyperbolic radial coordinate vs Euclidean
and bounded harmonic C64. This is not a trained Poincare-embedding
reproduction or autonomous discovery of language semantics.
"""
import argparse,json,gzip,hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path,connected_components
from .benchmark_blue_hmt_roles import unit
PIN='9ca6d1dcb75f822fdd66617f7d9da48142ace38dd544d6ad5e2feca1674ad3fe'

def source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:raise ValueError('exact official OEWN 2025 archive')
    nodes=set();edges=[]
    with gzip.open(path,'rb')as f:
        for ev,x in ET.iterparse(f,events=('end',)):
            if x.tag=='Synset':
                if x.attrib.get('partOfSpeech')=='n':
                    s=x.attrib['id'];nodes.add(s)
                    edges.extend((s,c.attrib['target'])for c in x if c.tag=='SynsetRelation'and c.attrib.get('relType')=='hypernym')
                x.clear()
            elif x.tag=='LexicalEntry':x.clear()
    ids=sorted(nodes);lookup={s:i for i,s in enumerate(ids)}
    ed=np.array(sorted({(lookup[a],lookup[b])for a,b in edges if a in lookup and b in lookup and a!=b}),int)
    return ids,ed
def graph(edges,n):
    a=csr_matrix((np.ones(len(edges),dtype=np.int8),(edges[:,0],edges[:,1])),shape=(n,n))
    return a
def rank(D,src,target,depth,penalty,ids):
    # All source-component nouns considered, excluding self only (a parent
    # relation is irreflexive). Known alternate parents are NOT masked.
    score=D+penalty*abs(depth[None,:]-(depth[src,None]-1))
    score[np.arange(len(src)),src]=np.inf
    y=score[np.arange(len(src)),target];rank=(score<y[:,None]-1e-9).sum(1)+1;ties=(abs(score-y[:,None])<=1e-9).sum(1)
    return dict(mrr=float(np.mean(1/(rank+(ties-1)/2))),top1=int(np.sum((rank==1)&(ties==1))),top10=int(np.sum(rank<=10)),n=len(src),median_rank=float(np.median(rank)))
def sqdist(Z,src):
    z=Z[src];return np.maximum(np.sum(z*z,axis=1)[:,None]+np.sum(Z*Z,axis=1)[None,:]-2*z@Z.T,0.)
def run(seed,ids,edges):
    rng=np.random.default_rng(seed);n=len(ids);parents=defaultdict(list)
    for a,b in edges:parents[int(a)].append(int(b))
    # One direct edge removed from children with multiple actual parents,
    # leaving at least one source parent. Distinct child CAL and HELD.
    elig=sorted(a for a,ps in parents.items()if len(ps)>1);rng.shuffle(elig);removed=[(a,int(rng.choice(parents[a])))for a in elig]
    remove=set(removed);train=np.array([tuple(x)for x in edges if tuple(x)not in remove],int)
    G=graph(train,n);U=G+G.T
    _,labels=connected_components(U,directed=False);big=np.argmax(np.bincount(labels));active=np.flatnonzero(labels==big);amap=np.full(n,-1,int);amap[active]=np.arange(len(active))
    u=U[active][:,active];g=G[active][:,active]
    removed=[(int(amap[a]),int(amap[b]))for a,b in removed if amap[a]>=0 and amap[b]>=0]
    # Node depth from nearest FIT root in directed reversed hierarchy.
    roots=np.flatnonzero(np.asarray(g.sum(1)).ravel()==0)
    if not len(roots):raise ValueError('FIT hierarchy roots absent')
    dep=shortest_path(g.T,directed=True,indices=roots,unweighted=True).min(0)
    # Rare unreachable cycles; exclude honestly from all candidates.
    good=np.flatnonzero(np.isfinite(dep));remap=np.full(len(dep),-1,int);remap[good]=np.arange(len(good));u=u[good][:,good];dep=dep[good]
    rem=[(int(remap[a]),int(remap[b]))for a,b in removed if remap[a]>=0 and remap[b]>=0];C=np.array(rem[:128],int);H=np.array(rem[128:384],int);assert len(C)==128 and len(H)==256
    # FIT graph landmarks only; target edges never present in distances.
    anchor=rng.choice(len(dep),64,replace=False);D=shortest_path(u,directed=False,indices=anchor,unweighted=True).T
    # If root restriction has disconnected nodes, finite missing distance
    # coordinates are explicit fallback; no invented source edge.
    finite=np.isfinite(D)
    if not finite.all():raise ValueError('FIT candidate graph not connected')
    mu=D.mean(0);sd=np.maximum(D.std(0),.5);F=((D-mu)/sd).astype(np.float32)
    direction=unit(F).astype(np.float32);R=(dep+1)/max(dep.max()+1,1)
    phase=F@rng.normal(size=(64,32)).astype(np.float32)/8
    Z=np.stack((np.cos(phase),np.sin(phase)),axis=-1).reshape(len(F),64).astype(np.float32)/np.sqrt(32)
    # All representations 64 real coordinates. Radius carries depth rather
    # than an extra coordinate; unit direction same as strong radial flat.
    configs=[('flat_landmark',F,None),('flat_radial',direction*R[:,None],None),('harmonic64',Z,None)]
    for a in (.25,.5,1.):
        radius=np.tanh(a*(dep+1)/2).clip(max=.999)
        configs.append(('poincare_radial',direction*radius[:,None],a))
    def dist(name,z,src):
        d=sqdist(z,src)
        if name=='poincare_radial':
            r=np.sum(z*z,axis=1);d=np.arccosh(np.maximum(1+2*d/np.maximum((1-r[src])[:,None]*(1-r)[None,:],1e-8),1.))
        return d
    reports=[]
    for mode in ('flat_landmark','flat_radial','harmonic64','poincare_radial'):
        opts=[]
        for name,z,a in configs:
            if name!=mode:continue
            d=dist(name,z,C[:,0])
            # Same CAL grid scaled to typical geometry distance.
            scale=float(np.median(d))
            for w in (0.,.05,.2,1.):
                r=rank(d,C[:,0],C[:,1],dep,w*scale,good)
                opts.append((r['mrr'],-w,a,w*scale,z,r))
        _,_,a,pen,z,r=max(opts,key=lambda x:(x[0],x[1]));h=rank(dist(mode,z,H[:,0]),H[:,0],H[:,1],dep,pen,good)
        raw=rank(dist(mode,z,H[:,0]),H[:,0],H[:,1],dep,0.,good)
        row=dict(mode=mode,alpha=a,penalty=pen,cal=r,held=h,distance_only=raw,point_bytes=256)
        reports.append(row);print(seed,row,flush=True)
    return dict(seed=seed,nouns=n,edges=len(edges),removed=len(remove),fit_edges=len(train),component=len(active),candidate_nouns=len(dep),cal=len(C),held=len(H),landmarks=64,results=reports)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,edges=source(a.xml);out=[]
    for seed in (12501,12502,12503):
        r=run(seed,ids,edges);out.append(r);Path(__file__).with_name('A70_RESULTS.json').write_text(json.dumps(dict(scope='OEWN2025 noun hierarchy direct edge holdout, FIT graph landmarks, independent C64 radial hyperbolic/Euclidean/harmonic geometry; no autonomous semantic or native claim',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',reference='https://arxiv.org/abs/1705.08039',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
