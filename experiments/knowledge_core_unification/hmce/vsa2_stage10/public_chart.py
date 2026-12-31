"""Public semantic chart qualification on an independent source cohort.
The learned sensor transform sees only actual observed view, not label.
"""
from collections import Counter
import json
import numpy as np
from ..vsa2_stage9.local_readout import fit
from ..vsa2_stage8.acquisition import field_identity
from ..schema import LABELS
from ...hkb.body import KnowledgeBody
from ...hkb.lattice import Field
from ...hkb.relation_example import event
from ...global_merge.experience_core import ExperienceCore,Experience
from .factors import views,field,WINDOWS

LOC=('hmce10-chart','time-evidence',103);P='temporal'
def run(c,data,seed,fp):
    # Fit-only labelled model, calibration chooses one window on independent factors.
    subset=lambda q:[(v,fs[0]) for g,part,t,fs,s,e,v in data if part in (q,q+'_unknown')]
    model=max([fit(subset('fit'),subset('cal'),w,'lexical') for w in WINDOWS],key=lambda m:(m.valid,-WINDOWS.index(m.window)))
    # Fresh independent source facts and chart geometry cohorts.
    temporal=('Yesterday at dawn','Today at dusk','Tomorrow at noon')
    subjects=('operator','surveyor','farmer','researcher','pilot','clerk','miner','driver','chemist','nurse','sailor','builder','reader','teacher','mechanic')
    rows=[]
    for j in range(15):
        split='fit' if j<8 else 'cal' if j<12 else 'held'
        for i,p in enumerate(temporal):
            t=f'{p}, an observation was recorded; the {subjects[j]} reported a condition, because an instrument responded.'
            s,e,v=views(c,t);rows.append((f'{j}:{i}',split,i,s,e,v))
    for j in range(18):
        t=f'The number {j+21} note reported an unspecified detail without stating a time.'
        s,e,v=views(c,t);rows.append((f'vague:{j}','contrast' if j<12 else 'held_unknown',None,s,e,v))
    assert len({s.pin for g,p,i,s,e,v in rows})==len(rows)
    def point(s,v,mode):
        if mode=='stock':return tuple(map(float,s.stock))
        k,score,margin=model.raw(v)
        confidence=max(0.,margin) if model.fields[k] is not None else -max(0.,margin)
        return tuple(map(float,np.r_[np.tanh(3*confidence),.05*s.stock[1:]]))
    def who(i):return 'time-unknown' if i is None else field_identity(P,field(0,i))
    arms={}
    for mode in ('stock','factor_sensor'):
        owner=ExperienceCore(KnowledgeBody('hmce10-chart',['sensor',who(None)]+[who(i) for i in range(3)],{P:('concept','descriptor')}),'hmce10-chart-owner-'+mode,scope=LOC[0])
        def packet(g,i,part):
            f=Field(()) if i is None else field(0,i)
            return event('obs-'+who(i),g,who(i),P,'sensor',partition=part,scope=LOC[0],context=LOC[1],time=LOC[2],after={LABELS[x]:list(w) for x,l,w in f.rows},after_levels={LABELS[x]:l for x,l,w in f.rows})
        def cohort(part):return tuple(Experience(packet(g,i,'fit' if part=='fit' else 'validate'),mode,point(s,v,mode)) for g,q,i,s,e,v in rows if q==part)
        result=owner.acquire(LOC[1],mode,cohort('fit'),cohort('cal'),cohort('contrast'),expected_digest=owner.digest());pin=owner.digest();ct=Counter()
        for g,part,i,s,e,v in rows:
            if not part.startswith('held'):continue
            f=Field(()) if i is None else field(0,i) # independent observed cue reference
            r=[owner.search(LOC,P,'concept','descriptor',f,point(s,v,mode),predicates=(P,),width=w,seed=seed,min_coverage=1.,max_score=.01) for w in (256,512)]
            a,b=r;assert a.status==b.status and not a.execution_permitted and not b.execution_permitted
            hit=None if a.search is None else a.search.candidate
            assert hit==(None if b.search is None else b.search.candidate)
            ct[a.status]+=1;ct['correct' if i is not None and hit is not None and hit[5]==who(i) else 'unknown_admit' if i is None and hit is not None else 'wrong' if hit is not None else 'refused']+=1
            fp.write(json.dumps(dict(seed=seed,track='public_chart',arm=mode,group=g,status=a.status,correct=i is not None and hit is not None and hit[5]==who(i)))+'\n')
        assert owner.digest()==pin;arms[mode]=dict(discovery=result['status'],fact_writes=result['fact_writes'],geometry_changed=result['geometry_changed'],counts=dict(ct))
    return dict(observations=len(rows),tokens=sum(len(s.ids) for _,_,_,s,_,_ in rows),codec_events=sum(e for _,_,_,_,e,_ in rows),arms=arms,observed_reference_only=True)
