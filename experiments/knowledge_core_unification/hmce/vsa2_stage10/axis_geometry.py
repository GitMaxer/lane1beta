"""64 independently calibrated category sensor regions, not new spatial axes.

Primary-label fixture only. Other labels are competitors, not evidence that
other semantic coordinates are absent. Sensor support is not factual truth.
"""
from collections import Counter
import json
import numpy as np
from ..vsa2_stage7.axis_coverage import (observe,field,identity,packet,LOCATION,PRED)
from ..vsa2_stage7.axis_corpus import rows,UNKNOWN
from ..vsa2_stage6.polysemy import unit,lex_features
from ..schema import LABELS
from .axis_fresh import TEXT,FRESH_UNKNOWN
from ...hkb.body import KnowledgeBody
from ...hkb.superposition import Memory,_probe
from ...hkb.joint import factual
from ...hkb.content_search import search
from ...global_merge.experience_core import ExperienceCore

WINDOWS=('whole','left','right','middle')
def features(core,text):
    o=observe(core,text);ids=o['ids'];assert ''.join(core.decode_tokens([i]) for i in ids)==' '+text
    a=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    n=len(ids);spans={'whole':np.arange(n),'left':np.arange(max(1,n//2)),'right':np.arange(n//2,n),'middle':np.arange(n//4,max(n//4+1,3*n//4))}
    out={}
    for k,i in spans.items():
        native=unit(a[i].mean(0));sub=tuple(ids[j] for j in i)
        lexical=lex_features(''.join(core.decode_tokens([j]) for j in sub),sub)
        out[k]=(native,lexical)
    return o,out
def feature(v,mode):
    a,b=v
    if mode=='native':return a
    if mode=='lexical':return b
    if mode=='hybrid':return np.r_[.5*a,np.sqrt(.75)*b]
    raise ValueError('explicit feature mode required')

def fit_model(dev,mode,local):
    fit=[r for r in dev if r[1]=='fit'];cal=[r for r in dev if r[1].startswith('cal')]
    models={}
    for w in WINDOWS if local else ('whole',):
        x=np.stack([feature(v[w],mode) for i,s,o,v in fit]);y=np.eye(64)[[i for i,s,o,v in fit]]
        a=np.linalg.solve(x@x.T+.35*np.eye(len(x)),y)
        z=np.stack([feature(v[w],mode) for i,s,o,v in cal])@x.T@a
        models[w]=(x,a,z)
    regions=[];truth=np.array([i for i,s,o,v in cal])
    for i in range(64):
        best=None
        for w,(x,a,z) in models.items():
            score=z[:,i];margin=score-np.max(np.delete(z,i,axis=1),axis=1)
            # Distinct bounded microzone topologies: a single centroid vs two
            # source-supported lobes. Never add an HMCE axis. Select only on
            # calibration, prefer compact geometry if evidence is tied.
            positive=x[np.array([j for j,_,_,_ in fit])==i]
            q=np.stack([feature(v[w],mode) for _,_,_,v in cal])
            shapes=(('single',np.stack([unit(positive.mean(0))])),('two_lobes',positive))
            for shape,centers in shapes:
                distance=np.maximum(0.,1-np.max(q@centers.T,axis=1))
                for s in np.unique(score[truth==i]):
                    for m in np.unique(margin[truth==i]):
                        if m<=0:continue
                        for radius in np.unique(distance[truth==i]):
                            ok=(score>=s-1e-12)&(margin>=m-1e-12)&(distance<=radius+1e-12)
                            if (ok&(truth!=i)).any():continue
                            n=int(ok.sum());value=(n,int(shape=='single'),-WINDOWS.index(w),-float(radius),float(m),float(s))
                            if n and (best is None or value>best[0]):best=(value,w,float(s)-1e-12,float(m)-1e-12,shape,float(radius)+1e-12,centers)
        regions.append(None if best is None else best[1:])
    return models,regions

def read(model,views,mode):
    models,regions=model;z={w:feature(views[w],mode)@x.T@a for w,(x,a,_) in models.items()}
    active=[];support=np.zeros(64)
    for i,r in enumerate(regions):
        if r is None:continue
        w,s,m,shape,radius,centers=r;x=z[w];margin=x[i]-np.max(np.delete(x,i))
        distance=max(0.,1-float(np.max(centers@feature(views[w],mode))))
        if x[i]>=s and margin>=m and distance<=radius:
            active.append(i);support[i]=max(0.,min(1.,float(margin)))
    # In this primary-label fixture distinguish competing admissions and unknown.
    return (active[0] if len(active)==1 else None),active,support

def run(core,seed,fp):
    dev=[]
    for i,j,split,text in rows():
        o,v=features(core,text);dev.append((i,split,o,v))
    for j,text in enumerate(UNKNOWN):
        o,v=features(core,text);dev.append((-1,'cal_unknown' if j<8 else 'held_unknown',o,v))
    for i,text in enumerate(TEXT):
        o,v=features(core,text);dev.append((i,'held_fresh',o,v))
    for text in FRESH_UNKNOWN:
        o,v=features(core,text);dev.append((-1,'held_fresh_unknown',o,v))
    assert len({o['pin'] for i,s,o,v in dev})==len(dev)
    owner=ExperienceCore(KnowledgeBody('hmce10-axis',['sensor']+[identity(i) for i in range(64)],{PRED:('concept','descriptor')},deep_limit=2048),'axis10-owner',scope=LOCATION[0])
    writes=owner.revise(tuple(packet(i,0,o) for i,s,o,v in dev if s=='fit'),expected_digest=owner.digest());assert len(writes)==128
    anchor=owner.digest();_,body=owner.views();mem={w:Memory.acquire(body,(PRED,),width=w,seed=seed) for w in (256,512)}
    for i in range(64):
        key=(*LOCATION,PRED,'concept',identity(i),'descriptor')
        for m in mem.values():
            status,f=m.recover(key);assert status=='recovered' and f.rows==field(i).rows
    arms={}
    for mode in ('native','lexical','hybrid'):
      for local in (False,True):
        a=mode+('-local' if local else '-whole');model=fit_model(dev,mode,local);ct=Counter();split_counts={}
        for i,s,o,v in dev:
            if not s.startswith('held'):continue
            y,active,support=read(model,v,mode)
            if y is not None:
                rr=[search(m,LOCATION,PRED,'concept','descriptor',field(y),min_coverage=1.,max_score=.01) for m in mem.values()]
                assert rr[0].candidate==rr[1].candidate and not any(r.execution_permitted for r in rr)
                if rr[0].candidate is None:y=None
            ct['known' if i>=0 else 'unknown']+=1
            category='correct' if y==i and i>=0 else 'wrong' if y is not None and i>=0 else 'refused' if i>=0 else 'unknown_admit' if y is not None else 'unknown_refused'
            ct[category]+=1;split_counts.setdefault(s,Counter())[category]+=1
            ct['ambiguous']+=len(active)>1
            fp.write(json.dumps(dict(seed=seed,track='axis',arm=a,primary=i,predicted=y,admissions=active,sensor_support=support.tolist()))+'\n')
        arms[a]=dict(counts=dict(ct),split_counts={k:dict(v) for k,v in split_counts.items()},calibrated_axes=sum(r is not None for r in model[1]),windows=dict(Counter(r[0] for r in model[1] if r is not None)),shapes=dict(Counter(r[3] for r in model[1] if r is not None)))
    assert owner.digest()==anchor
    return dict(observations=len(dev),tokens=sum(len(o['ids']) for _,_,o,_ in dev),codec_events=sum(o['codec_events'] for _,_,o,_ in dev),axes=64,source_writes=len(writes),dual_recovery=64,allocation={w:m.allocation() for w,m in mem.items()},arms=arms,owner_unchanged=True)
