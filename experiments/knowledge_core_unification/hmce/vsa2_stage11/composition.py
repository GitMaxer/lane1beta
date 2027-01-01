"""Independent factor candidates, event witnesses and non-imputing partial masks."""
from collections import Counter
import itertools,json
import numpy as np
from ..vsa2_stage10 import factors as prev
from ..vsa2_stage9.local_readout import fit,feature
from ..vsa2_stage8.acquisition import field_identity,merge
from ..schema import LABELS
from ...hkb.lattice import Field
from ...hkb.body import KnowledgeBody
from ...hkb.superposition import Memory,_probe
from ...hkb.joint import factual
from ...global_merge.experience_core import ExperienceCore
from .temporal import fixture,relative,transform,Witness
NAMES=prev.NAMES;AXES=prev.AXES;field=prev.field;equal=prev.equal;retrieve=prev.retrieve;WINDOWS=prev.WINDOWS
# Additional fit/cal families and a completely withheld phrase family.
T=(('During a prior interval','At the current instant','In the next interval'),
   ('Formerly','At this moment','In a future period'),
   ('In an earlier epoch','In the ongoing interval','In a forthcoming epoch'))
E=(('Recorded observations confirm this','A tentative explanation proposes this','A named observer reports this'),
   ('The experiment establishes this','A supposition suggests this','An observer testifies to this'),
   ('Instrumental evidence supports this','A speculative possibility is offered','A bystander recounts this'))
R=(('The maintainer reported a faulty pump','A faulty pump was reported by the maintainer','With a probe the maintainer reported a faulty pump'),
   ('The electrician reported a damaged switch','A damaged switch was reported by the electrician','With a scanner the electrician reported a damaged switch'),
   ('The supervisor reported a corroded bolt','A corroded bolt was reported by the supervisor','With a detector the supervisor reported a corroded bolt'))
C=(('because a coupling snapped','to avoid a failure'),('because the circuit opened','to prevent a stoppage'),('owing to a fracture','with the aim of avoiding damage'))
def corpus():
    out=list(prev.corpus())
    for combo in itertools.product(range(3),range(3),range(2),range(3)):
        t,r,c,e=combo;k=sum(combo)%3
        text=f'{T[k][t]}, {E[k][e]}; {R[k][r]}, {C[k][c]}.'
        part=('fit','cal','held_new')[k];group='factor11:'+':'.join(map(str,combo))
        out.append((group,part,text,tuple(field(i,j) for i,j in enumerate(combo))))
    assert len({x[2] for x in out})==len(out)==144
    return out

def partial(fields):
    """No guessing, no swapping factors; only disjoint typed admitted rows."""
    r=[]
    for i,f in enumerate(fields):
        if f is None:continue
        if len(f.rows)!=1 or f.rows[0][0] not in AXES[i]:return None
        r+=list(f.rows)
    return Field(tuple(sorted(r))) if r else None

def reconcile(a,b):
    # Two perspectives on the same address: an absent view is not disagreement.
    if a is None:return b
    if b is None:return a
    return a if equal(a,b) else None

def fit_views(fit_rows,cal_rows):
    candidates=[fit(fit_rows,cal_rows,w,m) for w in WINDOWS for m in ('native','lexical','hybrid')]
    candidates.sort(key=lambda m:(-m.valid,WINDOWS.index(m.window),m.mode))
    chosen=candidates[:1]
    # Incorporate another window/view only when it admits independent examples.
    alt=next((m for m in candidates[1:] if m.valid>0 and (m.window!=chosen[0].window or m.mode!=chosen[0].mode)),None)
    if alt is not None:chosen.append(alt)
    keys=chosen[0].keys;assert all(m.keys==keys for m in chosen)
    def logits(v):
        return np.mean([(m.x@feature(v[m.window],m.mode)+.25)@m.alpha for m in chosen],axis=0)
    def raw(v):
        z=logits(v);k=int(np.argmax(z));return k,float(z[k]),float(z[k]-np.partition(z,-2)[-2])
    ix={k:i for i,k in enumerate(keys)}
    key=lambda f:None if f is None else f.rows
    obs=[(raw(v),ix[key(f)]) for v,f in cal_rows];best=None
    for s in {z[1] for z,y in obs if z[0]==y and y!=len(keys)-1}:
        for m in {z[2] for z,y in obs if z[0]==y and y!=len(keys)-1 and z[2]>1e-8}:
            ok=[z[0]!=len(keys)-1 and z[1]>=s-1e-12 and z[2]>=m-1e-12 for z,y in obs]
            if any(a and z[0]!=y for a,(z,y) in zip(ok,obs)):continue
            val=(sum(ok),m,s)
            if best is None or val>best:best=val
    def read(v):
        k,s,m=raw(v)
        return chosen[0].fields[k] if best is not None and s>=best[2]-1e-12 and m>=best[1]-1e-12 else None
    return read,dict(views=[(m.window,m.mode,m.valid) for m in chosen],calibrated=0 if best is None else best[0])

def acquire(data,seed):
    fs={};packets=[]
    for g,p,t,fields,s,e,v in data:
        if p not in ('fit','cal'):continue
        for pred,f in zip(NAMES,fields):
            id=field_identity(pred,f);fs[pred,id]=f;packets.append(prev.packet(pred,f,g+':'+pred))
    owner=ExperienceCore(KnowledgeBody('hmce11-factor',['sensor']+sorted(i for p,i in fs),{p:('concept','descriptor') for p in NAMES},deep_limit=2048),'factor11-owner',scope=prev.PLACE[0])
    writes=0
    for start in range(0,len(packets),144):writes+=len(owner.revise(tuple(packets[start:start+144]),expected_digest=owner.digest()))
    assert writes==len(packets)
    _,body=owner.views();mem={w:Memory.acquire(body,NAMES,width=w,seed=seed) for w in (256,512)}
    for (p,i),f in fs.items():
        for m in mem.values():
            status,g=m.recover((*prev.PLACE,p,'concept',i,'descriptor'));assert status=='recovered' and equal(g,f)
    return owner,mem,fs,writes

def run(c,seed,fp):
    data=[]
    for g,p,t,fs in corpus():
        s,e,v=prev.views(c,t);data.append((g,p,t,fs,s,e,v))
    owner,mem,fs,writes=acquire(data,seed);pin=owner.digest()
    models={};base={}
    for i,p in enumerate(NAMES):
        def subset(q,old=False):return [(v,fields[i]) for g,part,t,fields,s,e,v in data if part in (q,q+'_unknown') and (not old or not g.startswith('factor11:'))]
        old=max([fit(subset('fit',True),subset('cal',True),w,'hybrid') for w in WINDOWS],key=lambda m:(m.valid,-WINDOWS.index(m.window)))
        base[p]=old;models[p]=fit_views(subset('fit'),subset('cal'))
    arms={};selection=[];intervention=Counter()
    for arm in ('stage10_text','multiview_text','witness_assisted','witness_swapped','witness_missing','witness_conflict'):
        ct=Counter();fc={p:Counter() for p in NAMES};splits={}
        for g,part,t,fields,s,e,v in data:
            if not part.startswith('held'):continue
            pred=[base[p].read(v) if arm=='stage10_text' else models[p][0](v) for p in NAMES]
            state=None if fields[0] is None else AXES[0].index(fields[0].rows[0][0])
            witness,ev,an,tol=fixture(g,state);status,j,_=relative(witness,ev,an,tol)
            if arm=='witness_assisted':
                if state is not None:
                    assert relative(transform(witness,81.,3.7),ev,an,tol*3.7)[:2]==(status,j)
                    assert relative(witness,an,ev,tol)[1]==2-j
                    intervention['translation_scale_pass']+=1;intervention['swap_pass']+=1
                pred[0]=reconcile(pred[0],field(0,j)) if j is not None else None
            elif arm=='witness_swapped':
                status,j,_=relative(witness,an,ev,tol)
                pred[0]=reconcile(pred[0],field(0,j)) if j is not None else None
            elif arm=='witness_missing':
                status,j,_=relative(tuple(r for r in witness if r.event!=ev or r.source!='clock2'),ev,an,tol)
                assert j is None;pred[0]=None
            elif arm=='witness_conflict':
                other=tuple(Witness(r.event,r.source,r.lo+30,r.hi+30) if r.event==ev and r.source=='clock2' else r for r in witness)
                status,j,_=relative(other,ev,an,tol);assert j is None;pred[0]=None
            pred=[retrieve(mem,p,f) for p,f in zip(NAMES,pred)]
            known=fields[0] is not None;correct=0;wrong=0
            for p,f,y in zip(NAMES,fields,pred):
                k='correct' if equal(f,y) else 'refused' if y is None else 'wrong' if f is not None else 'unknown_admit'
                fc[p][k]+=1;correct+=k=='correct';wrong+=k in ('wrong','unknown_admit')
            r=partial(pred);parts=0 if r is None else r.mask.bit_count()
            cat='complete_correct' if correct==4 else 'complete_wrong' if parts==4 else 'partial_correct' if parts and not wrong else 'partial_wrong' if parts else 'refused'
            if not known:cat='unknown_admit' if parts else 'unknown_refused'
            ct[cat]+=1;ct['admitted_factors']+=parts;ct['correct_factors']+=correct;ct['wrong_factors']+=wrong
            splits.setdefault(part,Counter())[cat]+=1
            if arm in ('multiview_text','witness_assisted') and r is not None:selection.append((arm,g,s,r,fields))
            fp.write(json.dumps(dict(seed=seed,track='composition',arm=arm,group=g,status=status,partition=part,category=cat,returned=None if r is None else r.rows,correct_factors=correct,wrong_factors=wrong))+'\n')
        arms[arm]=dict(counts=dict(ct),factor={p:dict(v) for p,v in fc.items()},splits={p:dict(v) for p,v in splits.items()})
    assert owner.digest()==pin
    # Actual source conflict in one factor cannot corrupt ten other addresses.
    p='time';f=field(0,0);who=field_identity(p,f);alt=Field(((AXES[0][0],58,(.1,.1,.8)),))
    clone=ExperienceCore.restore(owner.snapshot())
    clone.revise((prev.packet(p,alt,'stage11-conflict-a',who=who),prev.packet(p,alt,'stage11-conflict-b',who=who)),expected_digest=clone.digest())
    _,body=clone.views();key=(*prev.PLACE,p,'concept',who,'descriptor');fact=factual(body,_probe(key));conflict={}
    for width in (256,512):
        m=Memory.acquire(body,NAMES,width=width,seed=seed);st,_=m.recover(key);protected=sum(m.recover((*prev.PLACE,pr,'concept',id,'descriptor'))[0]=='recovered' for pr,id in fs if (pr,id)!=(p,who))
        conflict[width]=dict(status=st,protected=protected)
    return dict(observations=len(data),codec_events=sum(e for g,p,t,fs,s,e,v in data),writes=writes,component_fields=len(fs),allocation={w:m.allocation() for w,m in mem.items()},arms=arms,models={p:m[1] for p,m in models.items()},temporal_interventions=dict(intervention),conflict_mask=int(fact.conflict_mask),paired_mask=int(fact.paired.mask),conflict=conflict,owner_unchanged=owner.digest()==pin),data,owner,mem,selection
