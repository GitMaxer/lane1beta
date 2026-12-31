"""Calibration-qualified connected microzones over observed sensor views.
A graph is internal region geometry, never another canonical coordinate.
"""
import json
from collections import Counter
import numpy as np
from ..vsa2_stage7.axis_corpus import rows,UNKNOWN
from ..vsa2_stage7.axis_coverage import field,identity,packet,LOCATION,PRED
from ..vsa2_stage10.axis_geometry import features,feature,WINDOWS
from ..vsa2_stage10.axis_fresh import TEXT,FRESH_UNKNOWN
from ..vsa2_stage6.polysemy import unit
from ...hkb.body import KnowledgeBody
from ...hkb.superposition import Memory
from ...hkb.content_search import search
from ...global_merge.experience_core import ExperienceCore
from .axis_panel import PAIRS

def graph(points,negative):
    """Connect only source-supported vertices with a competitor-clear midpoint."""
    p=np.asarray(points,float);edges=[]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            middle=(p[i]+p[j])*.5
            # A segment may not cross a closer negative support point.
            if np.linalg.norm(p[i]-p[j])<=1.4 and np.min(np.linalg.norm(negative-middle,axis=1))>np.linalg.norm(p[i]-middle):
                edges.append((i,j))
    return p,tuple(edges)

def distances(q,p,edges):
    q=np.atleast_2d(q);d=np.min(np.linalg.norm(q[:,None,:]-p[None,:,:],axis=2),axis=1)
    for i,j in edges:
        a=p[i];v=p[j]-a;den=float(v@v)
        if den<=1e-14:continue
        t=np.clip((q-a)@v/den,0.,1.);d=np.minimum(d,np.linalg.norm(q-a-t[:,None]*v,axis=1))
    return d

def fit(dev,mode,local,geometry):
    f=[r for r in dev if r[1]=='fit'];cal=[r for r in dev if r[1].startswith('cal')]
    y=np.array([i for i,_,_,_ in f]);truth=np.array([i for i,_,_,_ in cal]);models={}
    for w in WINDOWS if local else ('whole',):
        x=np.stack([feature(v[w],mode) for _,_,_,v in f]);q=np.stack([feature(v[w],mode) for _,_,_,v in cal]);a=np.linalg.solve(x@x.T+.35*np.eye(len(x)),np.eye(64)[y])
        models[w]=(x,a,q,q@x.T@a)
    regions=[]
    for i in range(64):
        best=None
        for w,(x,a,q,z) in models.items():
            pos=x[y==i];score=z[:,i];margin=score-np.max(np.delete(z,i,axis=1),axis=1)
            p,e=graph(pos,x[y!=i])
            shapes={'single':(np.stack([unit(pos.mean(0))]),()),'lobes':(pos,()),'graph':(p,e)}
            for name in (('single','lobes','graph') if geometry=='adaptive' else (geometry,)):
                points,edges=shapes[name]
                if name=='graph' and not edges:continue
                dist=distances(q,points,edges)
                for s in np.unique(score[truth==i]):
                    for m in np.unique(margin[truth==i]):
                        if m<=1e-8:continue
                        for r in np.unique(dist[truth==i]):
                            admit=(score>=s-1e-12)&(margin>=m-1e-12)&(dist<=r+1e-12)
                            if (admit&(truth!=i)).any():continue
                            value=(int(admit.sum()),-len(points),-len(edges),-WINDOWS.index(w),-float(r),float(m),float(s))
                            if value[0] and (best is None or value>best[0]):best=(value,w,float(s)-1e-12,float(m)-1e-12,float(r)+1e-12,name,points,edges)
        regions.append(None if best is None else best[1:])
    return models,regions

def read(model,v,mode):
    models,rs=model;zs={w:feature(v[w],mode)@x.T@a for w,(x,a,_,_) in models.items()};active=[]
    for i,r in enumerate(rs):
        if r is None:continue
        w,s,m,rad,shape,p,e=r;z=zs[w]
        if z[i]>=s and z[i]-np.max(np.delete(z,i))>=m and distances(feature(v[w],mode),p,e)[0]<=rad:active.append(i)
    return (active[0] if len(active)==1 else None),active

def run(c,seed,fp):
    dev=[]
    def add(i,p,t):
        o,v=features(c,t);dev.append((i,p,o,v))
    for i,j,p,t in rows():add(i,p,t)
    for i,(a,b) in enumerate(PAIRS):add(i,'fit',a);add(i,'held_new',b)
    for i,t in enumerate(TEXT):add(i,'held_prior_fresh',t)
    for j,t in enumerate(UNKNOWN):add(-1,'cal_unknown' if j<8 else 'held_unknown',t)
    for t in FRESH_UNKNOWN:add(-1,'held_unknown_fresh',t)
    assert len({o['pin'] for _,_,o,_ in dev})==len(dev)
    owner=ExperienceCore(KnowledgeBody('hmce11-axis',['sensor']+[identity(i) for i in range(64)],{PRED:('concept','descriptor')},deep_limit=2048),'axis11-owner',scope=LOCATION[0])
    writes=owner.revise(tuple(packet(i,0,o) for i,p,o,_ in dev if p=='fit'),expected_digest=owner.digest());assert len(writes)==192
    pin=owner.digest();_,body=owner.views();mem={w:Memory.acquire(body,(PRED,),width=w,seed=seed) for w in (256,512)}
    for i in range(64):
        a=(*LOCATION,PRED,'concept',identity(i),'descriptor')
        for m in mem.values():
            st,g=m.recover(a);assert st=='recovered' and g.rows==field(i).rows
    arms={}
    for mode,local,geometry in (('native',True,'adaptive'),('hybrid',False,'single'),('hybrid',True,'single'),('hybrid',True,'lobes'),('hybrid',True,'graph'),('hybrid',True,'adaptive'),('lexical',True,'adaptive')):
        name=f'{mode}-{("local" if local else "whole")}-{geometry}';model=fit(dev,mode,local,geometry);ct=Counter();split={}
        for i,p,o,v in dev:
            if not p.startswith('held'):continue
            y,active=read(model,v,mode)
            if y is not None:
                r=[search(m,LOCATION,PRED,'concept','descriptor',field(y),min_coverage=1.,max_score=.01) for m in mem.values()]
                assert r[0].candidate==r[1].candidate and not any(x.execution_permitted for x in r)
                if r[0].candidate is None:y=None
            cat='correct' if y==i and i>=0 else 'wrong' if y is not None and i>=0 else 'refused' if i>=0 else 'unknown_admit' if y is not None else 'unknown_refused'
            ct[cat]+=1;ct['ambiguous']+=len(active)>1;split.setdefault(p,Counter())[cat]+=1
            fp.write(json.dumps(dict(seed=seed,track='microzone',arm=name,primary=i,predicted=y,partition=p,admissions=active))+'\n')
        rs=[x for x in model[1] if x is not None];arms[name]=dict(counts=dict(ct),splits={k:dict(v) for k,v in split.items()},qualified=len(rs),geometry=dict(Counter(x[4] for x in rs)),edges=sum(len(x[6]) for x in rs),vertices=sum(len(x[5]) for x in rs),sensor_region_bytes=sum(x[5].nbytes+16*len(x[6]) for x in rs))
    assert owner.digest()==pin
    return dict(observations=len(dev),codec_events=sum(o['codec_events'] for _,_,o,_ in dev),source_writes=len(writes),dual_recovery=64,allocation={w:m.allocation() for w,m in mem.items()},arms=arms,owner_unchanged=True)
