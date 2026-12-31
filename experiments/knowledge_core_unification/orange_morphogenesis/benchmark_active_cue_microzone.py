"""M181 true source-current learned-cue receipt, independent held current
participant, no further demonstration. Old strict lexical routes bypass
overlay; exact acquisition only. Source retirement then requalification.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_transcript_native_flat import data
from .benchmark_active_lexical_morphogenesis import NEW
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD,HELD_BAD
from .active_demonstration_authority import retire,DemonstrationAuthority
from .active_cue_microzone import ActiveCueMemory
from .intervention_geometry import _pin
def run(seed,events,users,ids,rep,grammar,lexical,*,return_context=False):
    a,reg,o,evidence,frames,kw,train,qrows=data(None,seed,events,users,ids,rep,grammar,lexical)
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));support=set(map(str,u[23:25]));held=u[25:];inv={r.group:r for r in frames.rows}
    encoder={ids[q]:tuple(map(float,rep[q])) for q in ids};ep=_pin(('observed-native64-fixed',tuple(sorted(encoder.items()))))
    def encode(req):return encoder.get(req,())
    m=ActiveCueMemory(a,encode,ep,namespace=seed);learned=[]
    for r in qrows:
        if inv[r['cg'][0]].participant not in support:continue
        p=m.acquire(r['receipt'],r['request'],r['cg'],r['tg'],expected=m.pin(),min_participants=2)
        if p is not None:learned.append(r)
    p=m.pin();charts={(c.state,c.goal):c for c in o.charts};receipts=[];results={}
    for kind,idx in [('seen',0),('anchor',5),('observed_form',6),('unseen',0),('same_state',6),('unsupported',0)]:
        k=dict(total=0,base_correct=0,base_wrong=0,new_correct=0,new_wrong=0,refused=0,exact=0)
        for person in held:
            for action,(b,g) in STATES.items():
                ev=events[person,action];src=ev['source'];repeat=next(a0 for a0,(s,t) in STATES.items() if s==b and a0!=action);cg=(src,events[person,repeat]['source'])
                cur,x=a._physical(inv[src].raw);again,_=a._physical(inv[cg[1]].raw);cur=cur if cur is not None and cur==again else None
                qs=HELD_BAD if kind=='unsupported' else NEW[g] if kind=='unseen' else (GOALS[b if kind=='same_state' else g][idx],)
                for q in qs:
                    k['total']+=1;z=lexical(q);chart=charts.get((cur,z))
                    if z is not None:
                        if chart is None:k['refused']+=1;continue
                        good=(cur,z)==(b,g) and kind not in ('same_state','unsupported');k['base_correct']+=int(good);k['base_wrong']+=int(not good);continue
                    r=m.query(ids[q],cg,expected=p,expected_encoder=ep) if grammar[q]=='positive' else None
                    if r is None:k['refused']+=1;continue
                    pr=m.resolve(r,ids[q],cg,expected=p,expected_encoder=ep,expected_receipt=r.digest());assert pr is not None and not pr.execution_permitted and pr.vector==r.field
                    expected=charts.get((b,g));good=cur==b and expected is not None and r.field==tuple(map(float,expected.predict(x))) and kind not in ('same_state','unsupported')
                    k['new_correct']+=int(good);k['new_wrong']+=int(not good);k['exact']+=1
                    assert m.resolve(r,ids[q]+(0,),cg,expected=p,expected_encoder=ep,expected_receipt=r.digest()) is None
                    receipts.append((r,q,cg,ev,x,good))
        results[kind]=k
    if return_context:return dict(a=a,reg=reg,o=o,evidence=evidence,frames=frames,kw=kw,train=train,memory=m,encoder_pin=ep,learned=learned,receipts=receipts,results=results,held=held)
    lifecycle=dict(stale=0,removed=0,retained_exact=0,fields_unchanged=0)
    if learned:
        target=learned[0]['tg'][0];f=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=f.digest());new=DemonstrationAuthority(o,reg,evidence,f,**{j:v for j,v in nk.items() if j!='min_participants'})
        before=dict(m.fields());p2=m.refresh(new,expected=p);after=dict(m.fields())
        lifecycle['fields_unchanged']=sum(s in after and after[s]==z for s,z in before.items())
        for r,q,cg,ev,x,good in receipts:
            assert m.resolve(r,ids[q],cg,expected=p2,expected_encoder=ep,expected_receipt=r.digest()) is None;lifecycle['stale']+=1
            r2=m.query(ids[q],cg,expected=p2,expected_encoder=ep)
            if r2 is None:lifecycle['removed']+=1
            else:assert r2.field==r.field;lifecycle['retained_exact']+=1
    return dict(seed=seed,learned=len(learned),fields=len(m.fields()),results=results,lifecycle=lifecycle)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets,extra=tuple(q for v in NEW.values() for q in v));events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151,180101,180111,180121,180131,180141,180151):
        z=run(seed,events,users,ids,rep,grammar,lexical);rows.append(z);print(seed,z['learned'],z['results']['observed_form'],z['lifecycle'],flush=True)
    a.out.write_text(json.dumps(dict(scope='exact new cue microzone source proof, native BPE64 pinned geometry, independent held current participants; no new demonstration or execution permission',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
