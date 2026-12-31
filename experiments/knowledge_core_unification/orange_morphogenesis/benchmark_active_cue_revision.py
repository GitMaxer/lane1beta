"""M183 explicit simulated correction from misleading to actual intended
posture; both demonstrative frames are real HAPT before windows. Neither
goal name nor held outcome enters the microzone revision.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_transcript_native_flat import data
from .benchmark_active_lexical_morphogenesis import NEW
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS
from .active_demonstration_authority import retire,DemonstrationAuthority
from .demonstration_transcript import admit
from .active_cue_microzone import ActiveCueMemory
from .active_cue_revision import revise
from .intervention_geometry import _pin
from .cue_grounded_refinement import relmse

def run(seed,events,users,ids,rep,grammar,lexical,*,return_context=False):
    a,reg,o,evidence,frames,kw,train,qrows=data(None,seed,events,users,ids,rep,grammar,lexical)
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));support=set(map(str,u[23:25]));held=u[25:];demo=u[20:23]
    inv={r.group:r for r in frames.rows};physical={k:a._physical(r.raw) for k,r in inv.items()};charts={(c.state,c.goal):c for c in o.charts}
    encoder={ids[q]:tuple(map(float,rep[q])) for q in ids};ep=_pin(('observed-native64-fixed',tuple(sorted(encoder.items()))))
    def encode(req):return encoder.get(req,())
    candidates=[r for r in qrows if inv[r['cg'][0]].participant in support]
    result=[];contexts=[];used=set()
    for r in candidates:
        req=r['request']
        if req in used:continue
        cur,x=physical[r['cg'][0]]
        good=[g for b,g in charts if b==cur and r['receipt'].field==tuple(map(float,charts[b,g].predict(x)))]
        if len(good)!=1:continue
        g=good[0];bad=next(h for h in GOALS if h not in (cur,g))
        # Misleading external prompt selects different real posture; it
        # deliberately lies about intended goal but not measured raw state.
        trace=[];votes=[];conflict=False
        for person in demo:
            for a0 in (a0 for a0,(s,t) in STATES.items() if s==bad):
                ds=events[person,a0]['source'];trace.append(ds);z=physical[ds][0]
                if z is None:continue
                if votes and votes[0]!=z:conflict=True
                votes.append(z);break
            if conflict or len(votes)>=2:break
        tg=tuple(trace);wrong=admit(a,req,r['cg'],tg,**kw)
        if wrong is None or wrong.field!=tuple(map(float,charts[cur,bad].predict(x))):continue
        m=ActiveCueMemory(a,encode,ep,namespace=seed)
        for other in candidates:
            if other['request']!=req:m.acquire(other['receipt'],other['request'],other['cg'],other['tg'],expected=m.pin(),min_participants=2)
        p=m.acquire(wrong,req,r['cg'],tg,expected=m.pin(),min_participants=2)
        if p is None:continue
        # The external adjudicator explicitly retires one contradictory
        # observation; truthful measured replacement transcript survives.
        target=next((ds for ds in tg if ds not in r['tg']),None)
        if target is None:continue
        nf=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=nf.digest())
        new=DemonstrationAuthority(o,reg,evidence,nf,**{j:v for j,v in nk.items() if j!='min_participants'})
        corrected=admit(new,req,r['cg'],r['tg'],**nk)
        if corrected is None:continue
        old=[];protected=[]
        for person in held:
            for act,(b,h) in STATES.items():
                ev=events[person,act];src=ev['source'];repeat=next(a0 for a0,(s,t) in STATES.items() if s==b and a0!=act);cg=(src,events[person,repeat]['source'])
                pc,bx=physical[src];again,_=physical[cg[1]]
                if pc!=again or pc is None:continue
                if b==cur and h==g:
                    rr=m.query(req,cg,expected=p,expected_encoder=ep)
                    if rr is not None:old.append((rr,cg,ev,bx))
                for other in {rr['request'] for rr in candidates if rr['request']!=req}:
                    rr=m.query(other,cg,expected=p,expected_encoder=ep)
                    if rr is not None:protected.append((rr,other,cg))
        if not old:continue
        try:revise(m,new,wrong,req,r['cg'],tg,expected=p,min_participants=2)
        except ValueError:pass
        else:raise AssertionError('stale replacement admitted')
        assert m.pin()==p
        before_memory=__import__('copy').deepcopy(m) if return_context else None
        rec=revise(m,new,corrected,req,r['cg'],r['tg'],expected=p,min_participants=2);p2=rec.new_pin
        native_cases=[];protected_cases=[]
        exact=stale=correct=wrong_before=0;metric=[];protected_exact=protected_removed=0
        for rr,cg,ev,bx in old:
            fresh=m.query(req,cg,expected=p2,expected_encoder=ep)
            assert m.resolve(rr,req,cg,expected=p2,expected_encoder=ep,expected_receipt=rr.digest()) is None;stale+=1
            if fresh is None:continue
            wrong_before+=int(rr.field==tuple(map(float,charts[cur,bad].predict(bx))))
            correct+=int(fresh.field==tuple(map(float,charts[cur,g].predict(bx))))
            assert m.resolve(fresh,req,cg,expected=p2,expected_encoder=ep,expected_receipt=fresh.digest()).vector==fresh.field
            exact+=1
            if return_context:native_cases.append(dict(old=rr,new=fresh,cg=cg,event=ev,x=bx,request=req))
            # Outcome audit only after revision and query.
            teacher=np.asarray(vector(ev['after'],ev['before'],256,'boundary_state'))-bx
            olderr=float(relmse(np.asarray(rr.field),teacher));newerr=float(relmse(np.asarray(fresh.field),teacher))
            metric.append(dict(old_relative_mse=olderr,new_relative_mse=newerr,improved=newerr<olderr))
        for rr,other,cg in protected:
            fresh=m.query(other,cg,expected=p2,expected_encoder=ep)
            if fresh is None:protected_removed+=1
            else:
                assert fresh.field==rr.field;protected_exact+=1
                if return_context:protected_cases.append(dict(old=rr,new=fresh,cg=cg,request=other))
        result.append(dict(old_routes=len(old),wrong_before=wrong_before,correct_after=correct,exact=exact,stale_rejected=stale,removed_observations=len(rec.retired_observations),protected_fields=len(rec.protected_fields),protected_routes_exact=protected_exact,protected_routes_source_removed=protected_removed,atomic_invalid_rejected=True,metrics=metric))
        if return_context:contexts.append(dict(before=before_memory,after=m,revision=rec,encoder_pin=ep,cases=native_cases,protected_cases=protected_cases))
        used.add(req)
        if len(result)>=2:break
    return dict(seed=seed,eligible_support=len(candidates),corrections=result,train=train,contexts=contexts) if return_context else dict(seed=seed,eligible_support=len(candidates),corrections=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets,extra=tuple(q for v in NEW.values() for q in v));events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151,180101,180111,180121,180131,180141,180151):
        z=run(seed,events,users,ids,rep,grammar,lexical);rows.append(z);print(seed,z['corrections'],flush=True)
    a.out.write_text(json.dumps(dict(scope='explicit simulated adjudication of misleading but real demonstration; source-only atomic correction; held current participant not in support, physical outcome audit only',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
