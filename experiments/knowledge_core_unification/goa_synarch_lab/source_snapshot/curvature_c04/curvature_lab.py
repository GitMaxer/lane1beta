#!/usr/bin/env python3
"""C04 matched geometry and graph baselines; detached synthetic operator study."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, statistics, time
from pathlib import Path
from collections import deque,Counter
import numpy as np
METRICS=('E','H','S','C');FAMILIES=('tree','cycle','mixed')
EPS=1e-8

@dataclasses.dataclass
class Graph:
    n:int
    edges:tuple
    family:str
    factor_labels:tuple=()
    def version(self):
        return hashlib.sha256(repr((self.n,tuple(sorted(self.edges)),self.factor_labels)).encode()).hexdigest()

def graph_world(seed,family,scale=1):
    rng=np.random.default_rng(seed)
    if family=='tree':
        n=63*scale;edges=[((i-1)//2,i,'T')for i in range(1,n)]
    elif family=='cycle':
        n=63*scale;edges=[(i,(i+1)%n,'C')for i in range(n)]
    else:
        nt=15 if scale==1 else 31;nc=6 if scale==1 else 8;n=nt*nc
        edges=[(((t-1)//2)*nc+c,t*nc+c,'T')for t in range(1,nt)for c in range(nc)]
        edges += [(t*nc+c,t*nc+(c+1)%nc,'C')for t in range(nt)for c in range(nc)]
    p=rng.permutation(n);labels=()
    if family=='mixed':
        # Optional independent PUBLIC categorical metadata, not metric
        # coordinates. Main graph-only extraction never consults it.
        q=[None]*n
        tp=rng.permutation(nt);cp=rng.permutation(nc)
        for t in range(nt):
            for c in range(nc):q[int(p[t*nc+c])]=(int(tp[t]),int(cp[c]))
        labels=tuple(q)
    return Graph(n,tuple((int(p[a]),int(p[b]),r)for a,b,r in edges),family,labels)

def adjacency(g,role=None,undirected=True):
    a=[set()for _ in range(g.n)]
    for x,y,r in g.edges:
        if role is not None and r!=role:continue
        a[x].add(y)
        if undirected:a[y].add(x)
    return tuple(tuple(sorted(x))for x in a)

def bfs(adj,s):
    d=np.full(len(adj),-1,dtype=np.int32);d[s]=0;q=deque([s]);vis=edges=0
    while q:
        u=q.popleft();vis+=1
        for v in adj[u]:
            edges+=1
            if d[v]<0:d[v]=d[u]+1;q.append(v)
    return d,vis,edges

def apsp(adj):
    rows=[];vis=edges=0
    for s in range(len(adj)):
        d,v,e=bfs(adj,s);rows.append(d);vis+=v;edges+=e
    return np.stack(rows),vis,edges

def components(adj):
    labels=np.full(len(adj),-1,dtype=int);k=0
    for s in range(len(adj)):
        if labels[s]>=0:continue
        q=deque([s]);labels[s]=k
        while q:
            u=q.popleft()
            for v in adj[u]:
                if labels[v]<0:labels[v]=k;q.append(v)
        k+=1
    return labels,k

def factor_graphs(g,typed=True,supplied=False):
    if g.family!='mixed' or not typed:
        return (g,),np.arange(g.n,dtype=np.int32)[:,None]
    if supplied:
        if len(g.factor_labels)!=g.n:return None,None
        mapping=np.asarray(g.factor_labels,dtype=np.int32);t,c=mapping.T
        nt,nc=len(set(t)),len(set(c))
        if set(t)!=set(range(nt))or set(c)!=set(range(nc)):return None,None
    else:
        t,nt=components(adjacency(g,'C'));c,nc=components(adjacency(g,'T'))
        mapping=np.stack([t,c],axis=1).astype(np.int32)
    # Exact visible factorization only if each entity has a unique factor pair
    # and every cartesian cell exists. No latent generator IDs consulted.
    if nt*nc!=g.n or len(set(map(tuple,mapping)))!=g.n:
        return None,None
    if any((c[a]!=c[b] if r=='T'else t[a]!=t[b])for a,b,r in g.edges):return None,None
    te={(int(t[a]),int(t[b]),'T')for a,b,r in g.edges if r=='T'}
    ce={(int(c[a]),int(c[b]),'C')for a,b,r in g.edges if r=='C'}
    if any(a==b for a,b,_ in te|ce):return None,None
    return (Graph(nt,tuple(sorted(te)),'tree'),Graph(nc,tuple(sorted(ce)),'cycle')),mapping

def pairs_split(d,seed):
    a,b=np.triu_indices(len(d),1);ok=d[a,b]>0;a=a[ok];b=b[ok]
    rng=np.random.default_rng(seed);p=rng.permutation(len(a));n=len(p)
    if n<6:raise ValueError('insufficient finite pair labels')
    t=max(1,int(.60*n));v=max(t+1,int(.80*n))
    groups=[]
    for ids in (p[:t],p[t:v],p[v:]):
        groups.append((a[ids],b[ids],d[a[ids],b[ids]].astype(float)))
    assert not set(zip(groups[0][0],groups[0][1]))&set(zip(groups[2][0],groups[2][1]))
    return tuple(groups)

def spectral(adj,d):
    n=len(adj);A=np.zeros((n,n),dtype=float)
    for i,ns in enumerate(adj):A[i,list(ns)]=1
    L=np.diag(A.sum(1))-A
    vals,vec=np.linalg.eigh(L);idx=np.flatnonzero(vals>1e-8)[:d]
    y=vec[:,idx]
    if y.shape[1]<d:y=np.pad(y,((0,0),(0,d-y.shape[1])))
    std=np.maximum(np.std(y,axis=0),1e-6)
    return y/std

def project(x,metric):
    if metric=='H':
        norm=np.linalg.norm(x,axis=1,keepdims=True)
        return x*np.minimum(1,.97/np.maximum(norm,EPS))
    if metric=='S':return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),EPS)
    if metric=='C':return (x+np.pi)%(2*np.pi)-np.pi
    return x

def init_points(adj,d,metric,seed,restart):
    rng=np.random.default_rng(seed+931*restart);n=len(adj)
    if restart==0:
        u=spectral(adj,d)
        if metric=='C':
            x=rng.normal(0,.08,(n,d));x[:,0]=np.arctan2(u[:,1],u[:,0])if d>1 else u[:,0]
        elif metric=='S':x=u+rng.normal(0,.02,(n,d))
        else:x=.10*u+rng.normal(0,.02,(n,d))
    else:
        x=rng.normal(0,.18,(n,d))
        if metric=='C':x*=2
    return project(x,metric)

def metric_grad(x,y,metric):
    delta=x-y
    if metric in ('E','C'):
        if metric=='C':delta=(delta+np.pi)%(2*np.pi)-np.pi
        d=np.sqrt(np.sum(delta*delta,axis=1)+EPS)
        gx=delta/d[:,None];return d,gx,-gx
    if metric=='S':
        dot=np.clip(np.sum(x*y,axis=1),-1+1e-7,1-1e-7)
        d=np.arccos(dot);den=np.sqrt(np.maximum(1-dot*dot,1e-7))
        return d,-y/den[:,None],-x/den[:,None]
    if metric=='H':
        a=np.maximum(1-np.sum(x*x,axis=1),1e-5);b=np.maximum(1-np.sum(y*y,axis=1),1e-5)
        q=np.sum(delta*delta,axis=1);z=np.maximum(1+2*q/(a*b),1+1e-7)
        d=np.arccosh(z);den=np.sqrt(np.maximum(z*z-1,1e-7))
        gx=(4*delta/(a*b)[:,None]+4*q[:,None]*x/(a*a*b)[:,None])/den[:,None]
        gy=(-4*delta/(a*b)[:,None]+4*q[:,None]*y/(a*b*b)[:,None])/den[:,None]
        return d,gx,gy
    raise ValueError(metric)

def distances(x,y,metric):
    # Inference-only numeric kernels: exact same distance formulas without
    # allocating analytic derivative matrices used by stress fitting.
    delta=x-y
    if metric in ('E','C'):
        if metric=='C':delta=(delta+np.pi)%(2*np.pi)-np.pi
        return np.sqrt(np.sum(delta*delta,axis=1)+EPS)
    if metric=='S':
        return np.arccos(np.clip(np.sum(x*y,axis=1),-1+1e-7,1-1e-7))
    if metric=='H':
        a=np.maximum(1-np.sum(x*x,axis=1),1e-5);b=np.maximum(1-np.sum(y*y,axis=1),1e-5)
        q=np.sum(delta*delta,axis=1);z=np.maximum(1+2*q/(a*b),1+1e-7)
        return np.arccosh(z)
    raise ValueError(metric)

@dataclasses.dataclass
class Embedding:
    metric:str
    points:np.ndarray
    scale:float
    normalization:float
    val_rmse:float
    held_rmse:float
    fit_ms:float
    pair_updates:int
    restart:int

def rmse(e,group):
    a,b,t=group
    pred=distances(e.points[a].astype(float),e.points[b].astype(float),e.metric)*e.scale*e.normalization
    return float(np.sqrt(np.mean(((pred-t)/e.normalization)**2)))

def fit_embedding(adj,groups,d,metric,seed,steps=160,restarts=2):
    train,val,test=groups;a,b,target=train;norm=float(np.mean(target));t=target/norm
    weight=1/(t+.25);weight/=weight.mean();best=None;start=time.perf_counter_ns()
    for restart in range(restarts):
        x=init_points(adj,d,metric,seed,restart)
        d0=distances(x[a],x[b],metric)
        logscale=float(np.log(np.mean(t)/max(np.mean(d0),1e-4)))
        m=np.zeros_like(x);v=m.copy();ms=vs=0.
        for it in range(1,steps+1):
            d0,gx,gy=metric_grad(x[a],x[b],metric);scale=float(np.exp(logscale))
            residual=scale*d0-t
            # Smooth weighted stress, same loss and pair labels.
            coef=2*weight*residual/len(a);grad=np.zeros_like(x)
            np.add.at(grad,a,(coef*scale)[:,None]*gx);np.add.at(grad,b,(coef*scale)[:,None]*gy)
            if metric=='S':grad-=np.sum(grad*x,axis=1,keepdims=True)*x
            gn=np.linalg.norm(grad,axis=1,keepdims=True);grad*=np.minimum(1.,5/np.maximum(gn,EPS))
            gs=float(np.clip(np.sum(coef*scale*d0),-5,5))
            m=.9*m+.1*grad;v=.999*v+.001*grad*grad;ms=.9*ms+.1*gs;vs=.999*vs+.001*gs*gs
            lr=.025*(.35+.65*(1-it/(steps+1)))
            x-=lr*m/(1-.9**it)/(np.sqrt(v/(1-.999**it))+1e-8);x=project(x,metric)
            logscale=float(np.clip(logscale-lr*ms/(1-.9**it)/(np.sqrt(vs/(1-.999**it))+1e-8),-5,5))
        # Equal storage: quantize each candidate before validation.
        e=Embedding(metric,x.astype(np.float32),float(np.float32(np.exp(logscale))),float(np.float32(norm)),0.,0.,0.,len(a)*steps*restarts,restart)
        e.val_rmse=rmse(e,val);e.held_rmse=rmse(e,test)
        if best is None or e.val_rmse<best.val_rmse:best=e
    best.fit_ms=(time.perf_counter_ns()-start)/1e6
    return best

def fit_graph(g,seed,steps=160,typed=True,metrics=METRICS,supplied=False):
    factors,mapping=factor_graphs(g,typed,supplied)
    if factors is None:return None
    d=6//len(factors);out=[];setup=[]
    for j,f in enumerate(factors):
        adj=adjacency(f);start=time.perf_counter_ns();D,vis,edges=apsp(adj);groups=pairs_split(D,seed+941*j)
        ms=(time.perf_counter_ns()-start)/1e6
        models={m:fit_embedding(adj,groups,d,m,seed+1889*j,steps)for m in metrics}
        out.append(dict(graph=f,adj=adj,D=D,groups=groups,models=models))
        setup.append(dict(nodes=f.n,edges=len(f.edges),apsp_visits=vis,apsp_edge_reads=edges,apsp_ms=ms,
                          train_pairs=len(groups[0][0]),validation_pairs=len(groups[1][0]),held_pairs=len(groups[2][0])))
    return dict(graph=g,mapping=mapping,factors=out,setup=setup,version=g.version())

def predict(e,i,j):
    return distances(e.points[np.asarray(i)].astype(float),e.points[np.asarray(j)].astype(float),e.metric)*e.scale*e.normalization

def score_ranking(true,pred,k=5):
    idx=np.argsort(pred,kind='stable')[:k]
    threshold=np.sort(true)[min(k-1,len(true)-1)]
    valid=float(np.mean(true[idx]<=threshold+1e-8))
    top1=float(true[int(np.argmin(pred))]<=np.min(true)+1e-8)
    # Normalized regret penalizes farther-than-best result; ties accepted.
    regret=float((true[int(np.argmin(pred))]-np.min(true))/max(np.mean(true),EPS))
    return valid,top1,regret

def queries_for(fit,seed,count=24,candidates=12):
    rng=np.random.default_rng(seed);g=fit['graph'];mapping=fit['mapping'];rows=[]
    if len(fit['factors'])==1:
        held=fit['factors'][0]['groups'][2];neighbors={}
        for i,j in zip(held[0],held[1]):
            neighbors.setdefault(int(i),[]).append(int(j));neighbors.setdefault(int(j),[]).append(int(i))
        eligible=[i for i,v in neighbors.items()if len(v)>=candidates]
        if not eligible:return []
        for s in rng.choice(eligible,min(count,len(eligible)),replace=False):
            cand=neighbors[int(s)];c=tuple(map(int,rng.choice(cand,candidates,replace=False)))
            rows.append((int(s),c,(1.,)))
    else:
        # At least one active factor pair must be HELD, not just a
        # novel combination of already-fitted factor distances.
        hp=[{tuple(sorted((int(a),int(b)))) for a,b in zip(f['groups'][2][0],f['groups'][2][1])}for f in fit['factors']]
        for i,s in enumerate(rng.permutation(g.n)):
            if len(rows)>=count:break
            w=(1.,0.)if len(rows)%6==0 else (0.,1.)if len(rows)%6==1 else (float(rng.uniform(.15,.85)),0.)
            w=(w[0],1-w[0])
            cand=[k for k in range(g.n)if k!=s and any(w[j]>0 and tuple(sorted((int(mapping[s,j]),int(mapping[k,j]))))in hp[j]for j in range(len(hp)))]
            if len(cand)<candidates:continue
            c=tuple(map(int,rng.choice(cand,candidates,replace=False)));rows.append((int(s),c,w))
    return rows

def exact_query(fit,q,precomputed=False):
    s,c,w=q;M=fit['mapping'];vals=[];vis=edges=look=0
    for j,f in enumerate(fit['factors']):
        if w[j]==0:continue
        src=int(M[s,j]);dst=M[np.asarray(c),j]
        if precomputed:d=f['D'][src,dst];look+=len(c)
        else:
            d0,v,e=bfs(f['adj'],src);vis+=v;edges+=e;d=d0[dst];look+=len(c)
        if np.any(d<0):raise ValueError('query disconnected')
        vals.append(w[j]*d.astype(float)**2)
    return np.sqrt(np.sum(vals,axis=0)),vis,edges,look

def geom_query(fit,q,choice):
    s,c,w=q;M=fit['mapping'];vals=[];ops=0
    for j,f in enumerate(fit['factors']):
        if w[j]==0:continue
        e=f['models'][choice[j]];src=np.repeat(M[s,j],len(c));dst=M[np.asarray(c),j]
        d=predict(e,src,dst);vals.append(w[j]*d*d);ops+=len(c)
    return np.sqrt(np.sum(vals,axis=0)),ops

def choices(fit,global_best):
    n=len(fit['factors']);out={m* n:tuple([m]*n)for m in METRICS}
    topo=tuple('H'if f['graph'].family=='tree'else'C'for f in fit['factors'])
    adapt=tuple(min(f['models'],key=lambda m:f['models'][m].val_rmse)for f in fit['factors'])
    out['topology']=topo;out['validation_selected']=adapt;out['global_fit_best']=tuple([global_best]*n)
    if n==2:out['HC']=('H','C');out['CH']=('C','H')
    return out

def evaluate_visible(fit,queries,global_best):
    ch=choices(fit,global_best);scores={k:dict(n=0,top5=0.,top1=0.,regret=0.,distance_rmse=0.,score_evals=0,ms=0.)for k in ch}
    work=dict(visits=0,edge_reads=0,lookup_rows=0,bfs_ms=0.,table_ms=0.,queries=len(queries))
    for q in queries:
        t=time.perf_counter_ns();true,v,e,l=exact_query(fit,q,False);work['bfs_ms']+=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();check,_,_,_=exact_query(fit,q,True);work['table_ms']+=(time.perf_counter_ns()-t)/1e6
        assert np.array_equal(true,check);work['visits']+=v;work['edge_reads']+=e;work['lookup_rows']+=l
        for k,m in ch.items():
            t=time.perf_counter_ns();pred,ops=geom_query(fit,q,m);ms=(time.perf_counter_ns()-t)/1e6
            a,b,c=score_ranking(true,pred);z=scores[k];z['n']+=1;z['top5']+=a;z['top1']+=b;z['regret']+=c
            z['distance_rmse']+=float(np.sqrt(np.mean((true-pred)**2))/max(np.mean(true),EPS));z['score_evals']+=ops;z['ms']+=ms
    for z in scores.values():
        for k in ('top5','top1','regret','distance_rmse'):z[k]/=max(1,z['n'])
    return dict(choices={k:list(v)for k,v in ch.items()},scores=scores,exact={'top5':1.,'top1':1.,**work})

def model_summary(fit):
    rows=[]
    for f,setup in zip(fit['factors'],fit['setup']):
        rows.append(dict(family=f['graph'].family,setup=setup,models={k:{'val_rmse':v.val_rmse,'held_rmse':v.held_rmse,'fit_ms':v.fit_ms,'pair_updates':v.pair_updates,'restart':v.restart}for k,v in f['models'].items()}))
    n=fit['graph'].n
    # 6 coordinates/entity, 2 reserved scalar slots; mixed compact cost
    # separately includes quotient mapping and factor coordinates.
    compact=sum(f['graph'].n*(6//len(fit['factors']))*4+8 for f in fit['factors'])
    if len(fit['factors'])>1:compact+=n*len(fit['factors'])*4
    graph_csr=(n+1)*4+2*len(fit['graph'].edges)*4
    table=sum(f['D'].size*2 for f in fit['factors'])
    return dict(factors=rows,storage=dict(equal_coord_bytes=n*6*4+16,compact_factor_bytes=compact,
       graph_undirected_csr_bytes=graph_csr,exact_factor_table_int16_bytes=table,
       factor_mapping_bytes=fit['mapping'].nbytes if len(fit['factors'])>1 else 0))

def revise(g,seed,fraction=.20):
    rng=np.random.default_rng(seed);p=np.arange(g.n);ids=rng.permutation(g.n)[:2*int(fraction*g.n/2)]
    p[ids[::2]],p[ids[1::2]]=p[ids[1::2]].copy(),p[ids[::2]].copy()
    new=Graph(g.n,tuple((int(p[a]),int(p[b]),r)for a,b,r in g.edges),g.family)
    assert sorted(map(len,adjacency(g)))==sorted(map(len,adjacency(new)))
    assert g.version()!=new.version()
    return new,int(np.sum(p!=np.arange(g.n)))

def structural_revise(g,seed):
    rng=np.random.default_rng(seed)
    if g.family=='tree':
        edges=list(g.edges);out={a for a,_,_ in edges};leaf=[i for i,(a,b,r)in enumerate(edges)if b not in out]
        n=max(1,int(.12*len(edges)));chosen=rng.choice(leaf,min(n,len(leaf)),replace=False)
        for i in chosen:
            a,b,r=edges[int(i)]
            candidates=[u for u in range(g.n)if u!=a and u!=b and u in out]
            edges[int(i)]=(int(rng.choice(candidates)),b,r)
        return Graph(g.n,tuple(edges),g.family),len(chosen)
    if g.family=='cycle':
        edges=list(g.edges);seen={(a,b)for a,b,_ in edges};n=max(1,int(.10*len(edges)))
        for _ in range(n):
            while True:
                a,b=map(int,rng.choice(g.n,2,replace=False))
                if (a,b)not in seen and (b,a)not in seen:break
            edges.append((a,b,'C'));seen.add((a,b))
        return Graph(g.n,tuple(edges),g.family),n
    factors,M=factor_graphs(g);a,b=factors
    aa,n=structural_revise(a,seed+7);bb,m=structural_revise(b,seed+11)
    lookup={tuple(map(int,v)):i for i,v in enumerate(M)}
    edges=[(lookup[x,c],lookup[y,c],'T')for x,y,_ in aa.edges for c in range(b.n)]
    edges +=[(lookup[t,x],lookup[t,y],'C')for x,y,_ in bb.edges for t in range(a.n)]
    return Graph(g.n,tuple(edges),g.family),n*b.n+m*a.n

def require_current_geometry(fit,g):
    if fit['version']!=g.version():raise ValueError('stale_geometry_source_version')
    # Current geometry authorizes candidate ranking only, never factual proof.
    return True

def revision_trial(fit,seed,global_best,steps,structural=False):
    new,changed=structural_revise(fit['graph'],seed)if structural else revise(fit['graph'],seed)
    # Current graph query labels; no stale map authority.
    nf=fit_graph(new,seed+77,steps,metrics=METRICS)
    if nf is None:return {'refused':True,'reason':'factorization_failed'}
    rows=queries_for(nf,seed+111,count=24)
    old_choice=choices(fit,global_best)['validation_selected'];new_choice=choices(nf,global_best)['validation_selected']
    pre=fit['version'];post=nf['version'];assert pre!=post
    try:require_current_geometry(fit,new)
    except ValueError as exc:assert str(exc)=='stale_geometry_source_version'
    else:raise AssertionError('stale geometry admitted as current')
    assert require_current_geometry(nf,new)
    stale=[];current=[]
    for q in rows:
        true,_,_,_=exact_query(nf,q);a,_=geom_query(fit,q,old_choice);b,_=geom_query(nf,q,new_choice)
        stale.append(score_ranking(true,a));current.append(score_ranking(true,b))
    return dict(refused_stale_as_current=True,change_kind='structural'if structural else'identity',changed_items=changed,old_version=pre,new_version=post,
                stale_diagnostic_top5=float(np.mean([x[0]for x in stale])),refit_top5=float(np.mean([x[0]for x in current])),
                stale_diagnostic_top1=float(np.mean([x[1]for x in stale])),refit_top1=float(np.mean([x[1]for x in current])),
                exact_top5=1.,queries=len(rows),old_choice=old_choice,new_choice=new_choice)

def ppr(adj,s,iterations=24):
    n=len(adj);p=np.zeros(n);p[s]=1.;restart=p.copy();alpha=.20
    for _ in range(iterations):
        z=alpha*restart
        for i,ns in enumerate(adj):
            if ns:z[list(ns)]+=(1-alpha)*p[i]/len(ns)
            else:z[s]+=(1-alpha)*p[i]
        p=z
    return p

def withheld_trial(g,seed,steps=120):
    rng=np.random.default_rng(seed);n_hold=max(1,int(.10*len(g.edges)));ids=set(map(int,rng.choice(len(g.edges),n_hold,replace=False)))
    missing=[e for i,e in enumerate(g.edges)if i in ids];obs=Graph(g.n,tuple(e for i,e in enumerate(g.edges)if i not in ids),g.family,g.factor_labels)
    adj=adjacency(obs);D,_,_=apsp(adj);groups=pairs_split(D,seed+10)
    models={m:fit_embedding(adj,groups,6,m,seed+20,steps)for m in METRICS}
    indeg={r:np.zeros(g.n,dtype=int)for _,_,r in g.edges}
    for a,b,r in obs.edges:indeg[r][b]+=1
    full_out={}
    for a,b,r in g.edges:full_out.setdefault((a,r),set()).add(b)
    scores={k:[]for k in (*METRICS,'deficit','distance','ppr','combined','random')}
    pf=fit_graph(obs,seed+41,steps,metrics=METRICS)if g.family=='mixed'else None
    pl=fit_graph(obs,seed+41,steps,metrics=METRICS,supplied=True)if g.family=='mixed'else None
    for pre,factor in (('factor',pf),('public_label_factor',pl)):
        if factor is not None:
            for suf in ('exact','EE','HC','selected'):scores[pre+'_'+suf]=[]
    disconnected=0;unknown=0
    for s,target,r in missing:
        excluded=full_out.get((s,r),set())|{s};neg=[i for i in range(g.n)if i not in excluded]
        cand=np.array([target,*rng.choice(neg,min(15,len(neg)),replace=False)],dtype=int);rng.shuffle(cand)
        ti=int(np.flatnonzero(cand==target)[0]);unknown+=int((s,target,r)not in obs.edges)
        d=D[s,cand].astype(float);disconnected+=int(D[s,target]<0);d[d<0]=g.n+1
        deficit=indeg[r][cand].astype(float);pr=ppr(adj,s)[cand]
        pred={m:predict(e,np.repeat(s,len(cand)),cand)for m,e in models.items()}
        pred.update(deficit=deficit,distance=d,ppr=-pr,combined=deficit*(g.n+2)+d-pr,random=rng.random(len(cand)))
        for pre,pfactor in (('factor',pf),('public_label_factor',pl)):
            if pfactor is None:continue
            M=pfactor['mapping'];which=0 if r=='T'else 1;other=1-which
            # Explicit product relation hypothesis: unchanged other factor.
            # Same visible quotient information for exact and geometric arms.
            penalty=(M[cand,other]!=M[s,other]).astype(float)*(10*g.n)
            exact=pfactor['factors'][which]['D'][M[s,which],M[cand,which]].astype(float)
            exact[exact<0]=g.n+1;pred[pre+'_exact']=exact+penalty
            for key,choice in (('EE',('E','E')),('HC',('H','C')),
                               ('selected',tuple(min(f['models'],key=lambda m:f['models'][m].val_rmse)for f in pfactor['factors']))):
                e=pfactor['factors'][which]['models'][choice[which]]
                pred[pre+'_'+key]=predict(e,np.repeat(M[s,which],len(cand)),M[cand,which])+penalty
        for k,x in pred.items():
            # Expected reciprocal rank and hit@5 under exact ties (not ID tie-break).
            less=int(np.sum(x<x[ti]-1e-10));eq=int(np.sum(np.abs(x-x[ti])<=1e-10));ranks=np.arange(less+1,less+eq+1)
            scores[k].append((float(np.mean(1/ranks)),float(np.mean(ranks<=5)),float(np.mean(ranks==1))))
    out={k:{'mrr':float(np.mean([z[0]for z in v])),'hit5':float(np.mean([z[1]for z in v])),'hit1':float(np.mean([z[2]for z in v]))}for k,v in scores.items()}
    select=min(models,key=lambda m:models[m].val_rmse)
    return dict(missing_edges=n_hold,unknown_exact_observed=unknown,disconnected_targets=disconnected,
        finite_train_pairs=len(groups[0][0]),selected=select,scores=out,factorization_available=pf is not None,public_label_factorization_available=pl is not None,
        model_validation={m:e.val_rmse for m,e in models.items()},observed_version=obs.version())

def campaign(seed=2027010257,nfit=3,nheld=6,steps=160,scale=1,revision=True):
    t=time.perf_counter();rng=np.random.default_rng(seed)
    fit_seeds={f:list(map(int,rng.integers(1,2**30,size=nfit)))for f in FAMILIES}
    held_seeds={f:list(map(int,rng.integers(1,2**30,size=nheld)))for f in FAMILIES}
    fitstats=[];fit_links=[]
    for f in FAMILIES:
        for s in fit_seeds[f]:
            g=graph_world(s,f,scale);x=fit_graph(g,s+3,steps)
            assert x is not None;fitstats.append(dict(family=f,seed=s,**model_summary(x)))
            fit_links.append(dict(family=f,seed=s,**withheld_trial(g,s+5,max(80,steps//2))))
    avg={m:float(np.mean([z['models'][m]['val_rmse']for w in fitstats for z in w['factors']]))for m in METRICS}
    global_best=min(avg,key=avg.get)
    graph_names=('deficit','distance','ppr','combined');link_best=max(graph_names,key=lambda k:float(np.mean([x['scores'][k]['mrr']for x in fit_links])))
    geom_link_best=max(METRICS,key=lambda k:float(np.mean([x['scores'][k]['mrr']for x in fit_links])))
    held=[]
    for f in FAMILIES:
        for s in held_seeds[f]:
            g=graph_world(s,f,scale);x=fit_graph(g,s+3,steps);assert x is not None
            q=queries_for(x,s+7);assert q
            ev=evaluate_visible(x,q,global_best)
            row=dict(family=f,seed=s,summary=model_summary(x),visible=ev,
                     withheld=withheld_trial(g,s+5,max(80,steps//2)))
            if revision:
                row['revision']=revision_trial(x,s+11,global_best,steps)
                row['structural_revision']=revision_trial(x,s+13,global_best,steps,True)
            held.append(row)
    result=dict(scope='detached synthetic graph geometry ranking, no authoritative facts or native claims',
        params=dict(seed=seed,nfit=nfit,nheld=nheld,steps=steps,scale=scale,revision=revision),
        fit_seeds=fit_seeds,held_seeds=held_seeds,fit=dict(global_validation_rmse=avg,global_best=global_best,link_graph_best=link_best,link_geometry_best=geom_link_best,worlds=fitstats,withheld=fit_links),held=held)
    summary={}
    for f in FAMILIES:
        worlds=[w for w in held if w['family']==f];names=worlds[0]['visible']['scores'].keys();z={}
        for k in names:
            z[k]={j:float(np.mean([w['visible']['scores'][k][j]for w in worlds]))for j in ('top5','top1','regret','distance_rmse')}
        link={k:{j:float(np.mean([w['withheld']['scores'][k][j]for w in worlds if k in w['withheld']['scores']]))for j in ('mrr','hit5','hit1')}for k in sorted(set().union(*(set(w['withheld']['scores'])for w in worlds)))}
        assignments=Counter(tuple(w['visible']['choices']['validation_selected'])for w in worlds)
        rev=[w['revision']for w in worlds if 'revision'in w and 'stale_diagnostic_top5'in w['revision']]
        st=[w['structural_revision']for w in worlds if 'structural_revision'in w and 'stale_diagnostic_top5'in w['structural_revision']]
        summary[f]=dict(worlds=len(worlds),visible=z,validation_choices={str(k):v for k,v in assignments.items()},withheld=link,
            factorization_available=sum(w['withheld']['factorization_available']for w in worlds),public_label_factorization_available=sum(w['withheld']['public_label_factorization_available']for w in worlds),missing_edges=sum(w['withheld']['missing_edges']for w in worlds),disconnected_targets=sum(w['withheld']['disconnected_targets']for w in worlds),
            unknown_exact=sum(w['withheld']['unknown_exact_observed']for w in worlds),
            revision={k:float(np.mean([w[k]for w in rev]))for k in ('stale_diagnostic_top5','refit_top5','stale_diagnostic_top1','refit_top1')}if rev else {},
            structural_revision={k:float(np.mean([w[k]for w in st]))for k in ('stale_diagnostic_top5','refit_top5','stale_diagnostic_top1','refit_top1')}if st else {},
            exact_work={k:sum(w['visible']['exact'][k]for w in worlds)for k in ('visits','edge_reads','lookup_rows','queries','bfs_ms','table_ms')},
            geometry_work={k:sum(w['visible']['scores']['validation_selected'][k]for w in worlds)for k in ('score_evals','ms')})
    result['summary']=summary;result['elapsed_seconds']=time.perf_counter()-t
    def clean(x):
        if isinstance(x,dict):return {k:clean(v)for k,v in x.items()if not k.endswith('_ms')and k not in ('ms','elapsed_seconds','sha256')}
        if isinstance(x,list):return [clean(v)for v in x]
        return x
    result['sha256']=hashlib.sha256(json.dumps(clean(result),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--seed',type=int,default=2027010257);a.add_argument('--fit-worlds',type=int,default=3);a.add_argument('--held-worlds',type=int,default=6)
    a.add_argument('--steps',type=int,default=160);a.add_argument('--scale',type=int,default=1);a.add_argument('--no-revision',action='store_true');a.add_argument('--out',type=Path,default=Path('result.json'));z=a.parse_args()
    r=campaign(z.seed,z.fit_worlds,z.held_worlds,z.steps,z.scale,not z.no_revision)
    z.out.write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print('FIT selected',r['fit']['global_best'],r['fit']['global_validation_rmse'],'link graph',r['fit']['link_graph_best'],'geom',r['fit']['link_geometry_best'])
    for f,s in r['summary'].items():
        print(f,'validation choices',s['validation_choices'],'visible top5',[(k,round(v['top5'],4))for k,v in s['visible'].items()])
        print('held link',[(k,round(v['mrr'],4))for k,v in s['withheld'].items()],'disconnected',s['disconnected_targets'],'/',s['missing_edges'])
        print('revision',s['revision'],'structural',s['structural_revision'])
    print('digest',r['sha256'],'elapsed',r['elapsed_seconds'])
if __name__=='__main__':main()
