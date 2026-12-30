"""Prospective source-paired local chart graph. Detached, no native owner.
Actual orthogonal source maps learned on local independent pairs: no universal
reference in fit, no target IDs in edges, no factual or execution authority.
"""
from __future__ import annotations
from dataclasses import dataclass
import argparse,hashlib,json,math,sys
from itertools import combinations
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.spiking_language import _update_projector
SEEDS=(3473,3491,3499,3511)
EDGES=tuple((i,i+1)for i in range(7))+((0,3),(2,5),(4,7),(1,6))
S=16;CHARTS=9;D=160;V=7;EOS=6
CAL_MEAN=.8;CAL_MIN=.5;CYCLE=.25
ARMS=('factor','sync','independent_gauge')
DOSE=.055;TOL=2e-7;REL=3e-6
def need(ok,msg):
    if not ok:raise ValueError(msg)
def unit(x):
    n=float(np.linalg.norm(x));need(np.isfinite(n)and n>1e-12,'finite source');return x/n
def sha(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def rawsha(x):
    a=np.ascontiguousarray(x);return hashlib.sha256(a.tobytes()).hexdigest()
def digest(s):return hashlib.sha256(json.dumps(s,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def orth(rng):q,_=np.linalg.qr(rng.standard_normal((S,S)));return q
def polar(a):u,_,vt=np.linalg.svd(a,full_matrices=False);return u@vt
def held_scores(O,X,Y):return np.sum((X@O)*Y,axis=1)
def valid_rows(a,n):
    return type(a)is np.ndarray and a.dtype==np.float64 and a.shape==(n,S) and np.isfinite(a).all() and np.max(np.abs(np.linalg.norm(a,axis=1)-1))<=1e-10
@dataclass(frozen=True)
class Edge:
    u:int;v:int;fit_groups:tuple[str,...];cal_groups:tuple[str,...]
    map:np.ndarray;map_sha:str;fit_sha:tuple[str,str];cal_sha:tuple[str,str]
    mean:float;minimum:float;qualified:bool;source_pin:str
    cal_x:np.ndarray;cal_y:np.ndarray
@dataclass(frozen=True,eq=False)
class Route:
    owner:object;epoch:int;mode:str;maps:tuple;status:str
    worst:float;mean:float;sweeps:int;connected:tuple;allowed:tuple
    source_graph:str;initial_worst:float;cal_checks:tuple;execution_permitted:bool=False;fact_authority:bool=False
class Graph:
    def __init__(self):
        self._owner=object();self._edges={};self._used=set();self.epoch=0;self.issued=[]
    def observe(self,u,v,fit,cal,groups_fit,groups_cal):
        need(type(u)is int and type(v)is int and 0<=u<v<CHARTS and (u,v)not in self._edges and len(self._edges)<32,'edge identity/cap')
        need(type(fit)is tuple and type(cal)is tuple and len(fit)==len(cal)==2 and all(valid_rows(x,32)for x in fit)and all(valid_rows(x,16)for x in cal),'actual observed paired sensor tape')
        need(type(groups_fit)is tuple and type(groups_cal)is tuple and len(groups_fit)==32 and len(groups_cal)==16 and all(type(g)is str and 0<len(g)<=256 for g in groups_fit+groups_cal),'source group inventory')
        groups=groups_fit+groups_cal;need(len(set(groups))==48 and not self._used.intersection(groups),'declared source group replay')
        O=polar(fit[0].T@fit[1]);need(np.max(np.abs(O.T@O-np.eye(S)))<1e-12,'bounded orthogonal observation law')
        z=held_scores(O,*cal);mean=float(z.mean());minimum=float(z.min());qualified=mean>=CAL_MEAN and minimum>=CAL_MIN
        f=tuple(sha(x)for x in fit);c=tuple(sha(x)for x in cal);m=sha(O)
        pin=digest([u,v,groups_fit,groups_cal,f,c,m,mean,minimum,qualified])
        frozen=np.frombuffer(np.ascontiguousarray(O,dtype='<f8').tobytes(),dtype='<f8').reshape(S,S)
        cx,cy=(np.frombuffer(np.ascontiguousarray(z,dtype='<f8').tobytes(),dtype='<f8').reshape(16,S)for z in cal)
        e=Edge(u,v,groups_fit,groups_cal,frozen,m,f,c,mean,minimum,qualified,pin,cx,cy)
        self._edges[u,v]=e;self._used.update(groups);self.epoch+=1;self.issued.clear();return e
    def revoke(self,e):
        need(type(e)is Edge and self._edges.get((e.u,e.v)) is e,'exact current edge receipt')
        del self._edges[e.u,e.v];self.epoch+=1;self.issued.clear()
    def probe_current(self,e,probe,groups):
        need(type(e)is Edge and self._edges.get((e.u,e.v))is e,'exact current edge')
        need(type(probe)is tuple and len(probe)==2 and all(valid_rows(x,16)for x in probe),'actual prospective source probe')
        need(type(groups)is tuple and len(groups)==len(set(groups))==16 and all(type(g)is str and g and len(g)<=256 for g in groups) and not self._used.intersection(groups),'fresh source groups')
        self._used.update(groups)
        z=held_scores(e.map,*probe);ok=float(z.mean())>=CAL_MEAN and float(z.min())>=CAL_MIN
        result=dict(u=e.u,v=e.v,mean=float(z.mean()),minimum=float(z.min()),qualified=ok,probe_sha=tuple(sha(x)for x in probe),previous=e.source_pin)
        if not ok:self.revoke(e)
        return result
    def _active(self):
        for k,e in self._edges.items():
            need(k==(e.u,e.v)and sha(e.map)==e.map_sha and (sha(e.cal_x),sha(e.cal_y))==e.cal_sha,'current measured map and calibration pin')
        return [e for _,e in sorted(self._edges.items()) if e.qualified]
    def solve(self,mode):
        need(mode in ('tree','sync'),'fixed graph solution')
        es=self._active();adj=defaultdict(list)
        for e in es:adj[e.u].append((e.v,e.map));adj[e.v].append((e.u,e.map.T))
        maps={0:np.eye(S)};q=deque([0])
        while q:
            u=q.popleft()
            for v,O in sorted(adj[u],key=lambda x:x[0]):
                if v not in maps:maps[v]=O.T@maps[u];q.append(v)
        def residual():
            return [float(np.linalg.norm(e.map@maps[e.v]-maps[e.u])/math.sqrt(S)) for e in es if e.u in maps and e.v in maps]
        # Check all cycles at initial tree and final solution: the optimizer
        # must not average away an inconsistent cycle. No edge is deleted or
        # selected by outcome; conflict conservatively withholds the component.
        initial=residual();initial_bad=bool(initial and max(initial)>CYCLE)
        sweeps=0
        if mode=='sync':
            for i in range(64):
                delta=0.
                for u in sorted(maps):
                    if u==0:continue
                    proposal=polar(sum((O@maps[v] for v,O in adj[u] if v in maps),np.zeros((S,S))))
                    delta=max(delta,float(np.linalg.norm(proposal-maps[u])));maps[u]=proposal
                sweeps=i+1
                if delta<1e-10:break
        res=residual();checks=[]
        # New global proposal uses only fit maps. Verify every independent old
        # calibration tape against its actual locally observed residual, not an
        # average score or held truth. Fixed 1.25x local RMS and original gates.
        for e in es:
            if e.u not in maps or e.v not in maps:continue
            implied=maps[e.u]@maps[e.v].T
            z=held_scores(implied,e.cal_x,e.cal_y);local=held_scores(e.map,e.cal_x,e.cal_y)
            lr=float(np.sqrt(np.mean(np.sum((e.cal_x@e.map-e.cal_y)**2,axis=1))))
            gr=float(np.sqrt(np.mean(np.sum((e.cal_x@implied-e.cal_y)**2,axis=1))))
            ok=float(z.mean())>=CAL_MEAN and float(z.min())>=CAL_MIN and gr<=1.25*lr+1e-12
            checks.append(dict(u=e.u,v=e.v,local_rms=lr,global_rms=gr,ratio=gr/max(lr,1e-20),mean=float(z.mean()),minimum=float(z.min()),qualified=bool(ok)))
        bad=(initial_bad if mode=='tree' else False) or bool(res and max(res)>CYCLE) or any(not c['qualified']for c in checks)
        status='cycle_conflict' if bad else 'connected_candidate' if len(maps)>1 else 'isolated_root'
        # Root coordinate is not a semantic anchor: a conflicted connected
        # chart graph provides no candidate cross-chart route (including root).
        connected=tuple(sorted(maps));allowed=() if bad else connected
        frozen=tuple((u,np.frombuffer(np.ascontiguousarray(maps[u],dtype='<f8').tobytes(),dtype='<f8').reshape(S,S))for u in connected)
        pin=digest([(e.source_pin,e.qualified)for _,e in sorted(self._edges.items())])
        r=Route(self._owner,self.epoch,mode,frozen,status,max(res,default=0.),float(np.mean(res))if res else 0.,sweeps,connected,allowed,pin,max(initial,default=0.),tuple(checks))
        need(len(self.issued)<32,'bounded diagnostic issued receipts');self.issued.append(r);return r
    def current(self,r):
        return type(r)is Route and r.owner is self._owner and r.epoch==self.epoch and any(r is z for z in self.issued)
    def map(self,r,chart):
        need(self.current(r) and type(chart)is int and chart in r.allowed,'current qualified chart route required')
        return dict(r.maps)[chart]
def sensor(z,R,rng):
    return np.stack([unit(x@R+.04*rng.standard_normal(S))for x in z])
def latent(rng,n):return np.stack([unit(x)for x in rng.standard_normal((n,S))])
def make_graph(seed,kind='stable'):
    rng=np.random.default_rng(seed);R=np.stack([orth(rng)for _ in range(CHARTS)]);wrong=orth(rng);g=Graph();edges=[];held=[]
    for u,v in EDGES:
        sets=[]
        for n in (32,16,16):
            z=latent(rng,n);zv=z@wrong if kind=='conflict'and(u,v)==(1,6)else z
            X,Y=sensor(z,R[u],rng),sensor(zv,R[v],rng)
            sets.append((X,Y))
        if kind=='shuffle':
            sets[0]=(sets[0][0],np.roll(sets[0][1],7+u,axis=0))
        e=g.observe(u,v,sets[0],sets[1],tuple(f'{seed}/{u}/{v}/fit/{i}'for i in range(32)),tuple(f'{seed}/{u}/{v}/cal/{i}'for i in range(16)))
        edges.append(e);h=held_scores(e.map,*sets[2]);held.append(dict(u=u,v=v,mean=float(h.mean()),minimum=float(h.min()),qualified=e.qualified))
    probes=[]
    if kind=='revoke':
        for e in tuple(edges):
            if 7 in (e.u,e.v):g.revoke(e)
    elif kind=='drift':
        R[7]=R[7]@wrong
        for e in tuple(edges):
            if 7 not in (e.u,e.v):continue
            z=latent(rng,16);x,y=sensor(z,R[e.u],rng),sensor(z,R[e.v],rng)
            probes.append(g.probe_current(e,(x,y),tuple(f'{seed}/{e.u}/{e.v}/current/{i}'for i in range(16))))
    return rng,R,g,edges,held,probes
def route_report(g,r,R,seed):
    rng=np.random.default_rng(seed+991);z=latent(rng,48);X=np.stack([sensor(z,R[i],rng)for i in range(CHARTS)])
    maps=dict(r.maps);scores=[];path=[]
    for a,b in combinations(r.allowed,2):
        cos=np.sum((X[a]@maps[a])*(X[b]@maps[b]),axis=1);scores.extend(cos.tolist());path.append(dict(pair=[a,b],mean=float(cos.mean()),positive=int((cos>.8).sum())))
    return dict(status=r.status,allowed=r.allowed,connected=r.connected,worst=r.worst,mean_residual=r.mean,sweeps=r.sweeps,graph=r.source_graph,
                initial_worst=r.initial_worst,cal_checks=r.cal_checks,cal_qualified=sum(c['qualified']for c in r.cal_checks),cal_total=len(r.cal_checks),pair_count=len(scores),pair_cos=float(np.mean(scores)) if scores else None,gt08=sum(x>.8 for x in scores),path=path,unknown_refused=8 not in r.allowed)
def feature(raw,M,key,w,pos,prefix):
    i,c=key;need(0<=i<48 and 0<=c<8 and 0<=w<6 and pos in (0,1) and ((pos==0 and prefix is None)or(pos==1 and type(prefix)is int and 0<=prefix<V)),'actual committed source/prefix')
    x=raw[i,c,w]@M[c];a=np.zeros(D,np.float64);a[:S]=x;a[16+S*c:16+S*(c+1)]=.5*x
    a[144+pos]=1.25
    if pos:a[146+prefix]=.35
    a[154+w]=.15
    return np.ascontiguousarray(unit(a).astype(np.float32))
def candidate(W,x,e,budget):
    n=float(torch.linalg.vector_norm(torch.from_numpy(x).double())*torch.linalg.vector_norm(e.double()))
    if n<=1e-12 or not 0<budget/n<=.25:return None
    C=W.clone();_,measured=_update_projector(C,torch.from_numpy(x),e,budget/n)
    actual=float(torch.linalg.vector_norm((C-W).double()));need(abs(actual-measured)<=TOL+REL*actual,'native represented norm')
    if abs(actual-budget)>TOL+REL*budget:return None
    return C,actual,measured,budget/n
def writer_run(seed,kind,emit):
    rng,R,g,_,_,_=make_graph(seed)
    tr=g.solve('tree');sy=g.solve('sync')
    if sy.allowed!=tuple(range(8)):
        return dict(seed=seed,world=kind,status='ABSTAIN_GRAPH_NOT_QUALIFIED',writer_executed=False,graph=route_report(g,sy,R,seed))
    M={'factor':np.stack([np.eye(S)]*8),'sync':np.stack([g.map(sy,i)for i in range(8)])}
    # Independent per-chart gauge, same actual map norms and memory; diagnostic
    # only, violates calibrated cross-chart source route and carries no permit.
    rsh=np.random.default_rng(seed+85231);M['independent_gauge']=np.stack([M['sync'][i]@orth(rsh)for i in range(8)])
    H=rng.standard_normal((6,S));z=latent(rng,48*8).reshape(48,8,S);Y=np.argmax(z@H.T,axis=-1)if kind=='shared'else np.random.default_rng(seed+88701).integers(0,6,(48,8))
    raw=np.empty((48,8,6,S),np.float64)
    for c in range(8):
        for w in range(6):raw[:,c,w]=sensor(z[:,c],R[c],rng)
    init=torch.from_numpy(rng.standard_normal((D,V),dtype=np.float32)*.012);W={a:init.clone()for a in ARMS}
    holdA={(i,i//2%8)for i in range(18)if i%3==0};holdB={(i,i//2%8)for i in range(18,36)if i%3==0}
    A=[(i,c)for i in range(18)for c in range(8)if(i,c)not in holdA];B=[(i,c)for i in range(18,36)for c in range(8)if(i,c)not in holdB]
    novel=[(i,c)for i in range(36,48)for c in range(8)];event=0;refusals=0;maxnorm=0
    def panel(stage):
        out={}
        for a,w in W.items():
            by={}
            for c,ks in {'known_A':A,'known_B':B,'missing_A':sorted(holdA),'missing_B':sorted(holdB),'novel':novel}.items():
                rows=[]
                for key in ks:
                    t=int(Y[key]);x=feature(raw,M[a],key,4,0,None);s=torch.from_numpy(x)@w;winner=int(s.argmax());stop=None;ssha=None
                    if winner!=EOS:
                        q=feature(raw,M[a],key,4,1,winner);v=torch.from_numpy(q)@w;stop=int(v.argmax());ssha=rawsha(v.numpy())
                    rows.append(dict(key=key,target=t,winner=winner,stop=stop,exact=winner==t and stop==EOS,read_sha=rawsha(x),score_sha=rawsha(s.numpy()),stop_sha=ssha,fact_authority=False))
                by[c]=dict(n=len(rows),onset=sum(x['winner']==x['target']for x in rows),exact=sum(x['exact']for x in rows),case_exact=tuple(tuple(x['key'])for x in rows if x['exact']))
                emit(dict(kind='panel',seed=seed,world=kind,stage=stage,arm=a,cohort=c,rows=rows))
            out[a]=by
        return out
    before=panel('initial')
    for stage,ks in [('A',A),('B',B)]:
        for wave in range(3):
            for j in rng.permutation(len(ks)):
                key=ks[j];t0=int(Y[key]);w=wave%2 if stage=='A'else 2+wave%2
                for pos in (0,1):
                    prefix=None if not pos else t0;t=t0 if not pos else EOS;pre={}
                    for a in ARMS:
                        x=feature(raw,M[a],key,w,pos,prefix);err=-(torch.from_numpy(x)@W[a]).softmax(0);err[t]+=1;pre[a]=(x,err)
                    trial=None
                    for k in range(16):
                        budget=DOSE/(2**k);q={}
                        for a in ARMS:
                            x,e=pre[a];u=candidate(W[a],x,e,budget)
                            if u is None:break
                            q[a]=u
                        if len(q)==len(ARMS):trial=q;break
                    if trial is None:refusals+=1;emit(dict(kind='refusal',seed=seed,world=kind,event=event,stage=stage,key=key,pos=pos));event+=1;continue
                    ns=[];rec=[]
                    for a,v in trial.items():
                        C,n,m,gain=v;x,e=pre[a];ns.append(n);rec.append(dict(arm=a,actual=n,writer_norm=m,gain=gain,before=rawsha(W[a].numpy()),after=rawsha(C.numpy()),read_sha=rawsha(x),error_sha=rawsha(e.numpy())));W[a]=C
                    maxnorm=max(maxnorm,max(ns)-min(ns));emit(dict(kind='writer',seed=seed,world=kind,event=event,stage=stage,key=key,pos=pos,target=t,budget=budget,reductions=k,arms=rec));event+=1
        if stage=='A':mid=panel('A')
    end=panel('B');ret={}
    for a in ARMS:
        aa=set(mid[a]['known_A']['case_exact']);bb=set(end[a]['known_A']['case_exact'])
        ret[a]=dict(initial=len(aa),retained=len(aa&bb),lost=len(aa-bb),newly_correct=len(bb-aa))
    def strip(xs):return {a:{c:{k:v for k,v in z.items()if k!='case_exact'}for c,z in by.items()}for a,by in xs.items()}
    return dict(seed=seed,world=kind,status='COMPLETE',writer_executed=True,event_count=event,refusals=refusals,max_pair_norm=maxnorm,A=strip(mid),B=strip(end),retention=ret,
             budget=dict(feature_dims=D,projector_bytes=D*V*4,maps_bytes=8*S*S*8,edge_maps_bytes=len(EDGES)*S*S*8,edge_calibration_bytes=len(EDGES)*2*16*S*8,train_keys=(len(A),len(B)),held_cells=(len(holdA),len(holdB)),novel=len(novel)))
def test():
    _,R,g,es,_,_=make_graph(SEEDS[0]);a=g.solve('tree');b=g.solve('sync')
    need(b.allowed==tuple(range(8))and 8 not in b.allowed,'actual calibrated synchronization connectivity and unknown')
    need(b.worst<=CYCLE and all(x['qualified']for x in b.cal_checks),'independent measured edge calibration agreement')
    try:g.map(b,8)
    except ValueError:pass
    else:raise ValueError('unknown chart')
    g.revoke(es[-1]);need(not g.current(a),'stale route')
    _,_,q,_,_,_=make_graph(SEEDS[0],'conflict');need(q.solve('sync').status=='cycle_conflict' and not q.solve('tree').allowed,'contradictory cycle abstention')
    _,_,q,_,_,p=make_graph(SEEDS[0],'drift');need(all(not x['qualified']for x in p)and 7 not in q.solve('sync').allowed,'fresh drift probe disconnect')
    _,_,q,_,_,_=make_graph(SEEDS[0],'revoke');need(7 not in q.solve('sync').allowed,'revoked source path')
    W=torch.zeros((D,V));x=np.zeros(D,np.float32);x[0]=1;e=torch.tensor([1.,-1.,0.,0.,0.,0.,0.]);need(candidate(W,x,e,DOSE) is not None,'actual native writer')
    return 8
def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');p.add_argument('--raw');a=p.parse_args()
    torch.set_num_threads(1);print('controls PASS',test(),file=sys.stderr)
    if a.test:return
    h=hashlib.sha256();n={};f=open(a.raw,'x')if a.raw else None
    def emit(x):
        b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();h.update(b);k=x['kind'];n[k]=n.get(k,0)+1
        if f:f.write(b.decode())
    try:
        geometry=[]
        for seed in SEEDS:
            for k in ('stable','conflict','drift','revoke','shuffle'):
                _,R,g,es,hld,pr=make_graph(seed,k);a=g.solve('tree');b=g.solve('sync')
                z=dict(seed=seed,world=k,edges=[dict(u=e.u,v=e.v,mean=e.mean,minimum=e.minimum,qualified=e.qualified,fit_sha=e.fit_sha,cal_sha=e.cal_sha,map_sha=e.map_sha,pin=e.source_pin)for e in es],held=hld,probes=pr,tree=route_report(g,a,R,seed),sync=route_report(g,b,R,seed))
                geometry.append(z);emit(dict(kind='geometry',**z))
        r=[writer_run(seed,k,emit)for k in ('shared','random_response')for seed in SEEDS]
        print(json.dumps(dict(geometry=geometry,results=r,raw_sha256=h.hexdigest(),raw_counts=n),sort_keys=True,allow_nan=False))
    finally:
        if f:f.close()
if __name__=='__main__':main()
