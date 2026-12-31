"""64 independently enumerated semantic categories with source-qualified HKB.

Actual Flat input codec. Authored primary annotations, not native factual
learning. Every query uses an explicit observed source cue or a separately
labelled candidate-only diagnostic. Unknown axes never become zero evidence.
"""
import json
from hashlib import sha256
import numpy as np
from ..schema import LABELS
from ..vsa2_stage6.polysemy import lex_features,unit,digest
from ...hkb.lattice import Field
from ...hkb.body import KnowledgeBody
from ...hkb.relation_example import event
from ...hkb.superposition import Memory,_probe
from ...hkb.content_search import search
from ...hkb.joint import factual
from ...global_merge.experience_core import ExperienceCore
from .axis_corpus import rows,UNKNOWN
LOCATION=('hmce7-axis','typed-panel',41)
PRED='category'
def observe(core,text):
    ids=tuple(core.encode_text(text));v=unit(core.compute_stimulus_vec64(list(ids)).detach().float().cpu().numpy())
    assert len(v)==64 and core.last_temporal_report['mode']=='normal'
    a=np.stack([core.get_vec64(i).detach().float().cpu().numpy() for i in ids])
    n=unit(np.r_[unit(a.mean(0)),unit(np.mean(np.linspace(-1,1,len(a))[:,None]*a,axis=0))])
    l=lex_features(text,ids)
    pin=digest((text,ids,sha256(v.astype('<f8').tobytes()).hexdigest(),sha256(n.astype('<f8').tobytes()).hexdigest(),sha256(l.astype('<f8').tobytes()).hexdigest()))
    return dict(text=text,ids=ids,stock=v,native=n,lexical=l,hybrid=np.r_[np.sqrt(.25)*n,np.sqrt(.75)*l],pin=pin,codec_events=int(core.last_temporal_report['event_count']))
def field(i):return Field(((i,63,(0.,0.,1.)),))
def identity(i):return 'obs-axis-'+sha256(LABELS[i].encode()).hexdigest()[:20]
def packet(i,j,obs):
    k=identity(i);g='src-'+obs['pin'][:40]
    return event('axis-'+k,g,k,PRED,'sensor',partition='fit',scope=LOCATION[0],context=LOCATION[1],time=LOCATION[2],
                 after={LABELS[i]:[0.,0.,1.]},after_levels={LABELS[i]:63})
def fit(x,y):
    # Unit-normalized features, ridge trained on named primary target only.
    x=np.stack(x);y=np.asarray(y);models=np.eye(64)[y]
    w=x.T@np.linalg.solve(x@x.T+.45*np.eye(len(x)),models)
    cent=np.stack([unit(x[y==i].mean(0)) for i in range(64)])
    return w,cent
def predict(model,x):
    w,c=model;x=np.asarray(x);sc=x@w;o=np.argsort(sc,axis=1)
    y=o[:,-1];d=1-np.sum(x*c[y],axis=1);m=sc[np.arange(len(y)),y]-sc[np.arange(len(y)),o[:,-2]]
    return y,d,m
def calibrate(y,d,m,true):
    true=np.asarray(true);right=(true==y)&(true>=0);best=None
    for radius in np.unique(d[right]):
        for margin in np.unique(m[right]):
            ok=(d<=radius+1e-12)&(m>=max(margin-1e-12,1e-8))
            if not np.any(ok) or np.any(ok&~right):continue
            val=(int(ok.sum()),-float(radius),float(margin))
            if best is None or val>best[0]:best=(val,float(radius)+1e-12,max(float(margin)-1e-12,1e-8))
    return (-1.,2.) if best is None else best[1:]
def run(core,seed,fp):
    data=[]
    for i,j,split,text in rows():
        o=observe(core,text);data.append((i,j,split,o))
    for j,text in enumerate(UNKNOWN):
        o=observe(core,text);data.append((-1,j,'cal_unknown' if j<8 else 'held_unknown',o))
    assert len({o['pin'] for _,_,_,o in data})==len(data)
    for i,j,p,o in data:
        fp.write(json.dumps(dict(seed=seed,track='axis_observation',axis=i,part=p,**o),default=lambda x:x.tolist(),allow_nan=False)+'\n')
    fitrows=[(i,o) for i,j,p,o in data if p=='fit'];cal=[(i,o) for i,j,p,o in data if p.startswith('cal')];held=[(i,o) for i,j,p,o in data if p.startswith('held')]
    owner=ExperienceCore(KnowledgeBody('hmce7-axis',['sensor']+[identity(i) for i in range(64)],{PRED:('concept','descriptor')},deep_limit=2048),'axis-source-owner',scope=LOCATION[0])
    writes=owner.revise(tuple(packet(i,j,o) for i,j,p,o in data if p=='fit'),expected_digest=owner.digest())
    assert len(writes)==128
    anchor=owner.digest();_,body=owner.views()
    mem={w:Memory.acquire(body,(PRED,),width=w,seed=seed) for w in (256,512)}
    def key(i):return (*LOCATION,PRED,'concept',identity(i),'descriptor')
    def recovered(i,m):return m.recover(key(i))
    hkb=dict(recover={},search={},allocation={w:m.allocation() for w,m in mem.items()})
    for w,m in mem.items():
        recovered_n=correct_n=0
        for i in range(64):
            s,v=recovered(i,m);f=factual(body,_probe(key(i))).paired
            assert f.rows==field(i).rows and s=='recovered' and v.mask==f.mask
            np.testing.assert_allclose(v.vector(),f.vector(),rtol=0,atol=1e-8)
            recovered_n+=1
            q=search(m,LOCATION,PRED,'concept','descriptor',field(i),min_coverage=1.,max_score=.01)
            correct_n+=q.candidate==key(i)
            assert not q.execution_permitted
        hkb['recover'][w]=recovered_n;hkb['search'][w]=correct_n
        assert search(m,LOCATION,PRED,'concept','descriptor',Field(()),min_coverage=1.).status=='unknown_cue'
    arms={}
    for mode in ('stock','native','lexical','hybrid'):
        m=fit([o[mode] for i,o in fitrows],[i for i,o in fitrows])
        yc,dc,mc=predict(m,[o[mode] for i,o in cal]);radius,margin=calibrate(yc,dc,mc,[i for i,o in cal])
        yy,dd,mm=predict(m,[o[mode] for i,o in held]);expected=np.asarray([i for i,o in held])
        ok=(dd<=radius)&(mm>=margin);corr=(yy==expected)&(expected>=0);n=expected>=0
        # Diagnostic candidate search only; inferred primary axis is not an
        # observed field passed to the public ExperienceCore gate.
        hcorrect=hwrong=0
        for (i,o),y,a,d,g in zip(held,yy,ok,dd,mm):
            candidate=None
            if a:
                q=[search(mem[w],LOCATION,PRED,'concept','descriptor',field(int(y)),min_coverage=1.,max_score=.01) for w in (256,512)]
                assert q[0].candidate==q[1].candidate
                candidate=q[0].candidate
                hcorrect+=i>=0 and candidate==key(i);hwrong+=candidate is not None and (i<0 or candidate!=key(i))
            fp.write(json.dumps(dict(seed=seed,track='axis_candidate',mode=mode,source_pin=o['pin'],expected=i,raw=int(y),candidate=None if not a else int(y),radius=float(d),margin=float(g),hkb_candidate=candidate))+'\n')
        arms[mode]=dict(known=64,unknown=8,raw_correct=int((corr&n).sum()),correct=int((ok&corr).sum()),wrong=int((ok&n&~corr).sum()),unknown_admit=int((ok&~n).sum()),known_refused=int((~ok&n).sum()),
            radius=radius,margin=margin,diagnostic_hkb_correct=hcorrect,diagnostic_hkb_wrong=hwrong,cal_correct=int(((yc==np.asarray([i for i,o in cal]))&(yc>=0)).sum()))
    assert owner.digest()==anchor
    # Revoke exactly one witness: one axis becomes unsupported; no imputation.
    after=owner.revise(revocations=(writes[0].receipt,),expected_digest=anchor)
    _,newbody=owner.views();newm=Memory.acquire(newbody,(PRED,),width=256,seed=seed)
    assert recovered(0,newm)[0]=='missing'
    protected=0
    for i in range(1,64):
        a,b=recovered(i,mem[256]),recovered(i,newm)
        if a[0]==b[0]=='recovered' and np.allclose(a[1].vector(),b[1].vector(),rtol=0,atol=1e-8):protected+=1
    assert protected==63
    return dict(source_observations=len(data),tokens=sum(len(o['ids']) for _,_,_,o in data),codec_events=sum(o['codec_events'] for _,_,_,o in data),declared_axes=64,observed_source_writes=128,
                external_reference_hkb=hkb,arms=arms,revoked_axis_missing=True,protected_axes=protected,owner_before=anchor,owner_after=owner.digest(),unknown_mask_preserved=True)
