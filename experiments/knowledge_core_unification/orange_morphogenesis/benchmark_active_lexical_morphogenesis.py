"""M180 source-observed active clarification -> distributed cue geometry.
Support current participants and demonstration participants differ from
held current participants. No held future used to learn or admit. Semantic
identity of a new source is recovered by the qualified physical chart,
not supplied as a label. Exact form acquisition vs unseen paraphrase audit.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_demonstration_lifecycle import prepare
from .benchmark_transcript_native_flat import data
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD,HELD_BAD
from .active_demonstration_authority import retire,DemonstrationAuthority
from .demonstration_transcript import resolve
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

NEW={'standing':('adopt an upright stance','be vertical on both legs','hold an erect position'),
     'sitting':('lower yourself onto a seat','take a seated posture','be seated on a chair'),
     'lying':('repose on your back','assume a horizontal position','be recumbent on the floor')}
def run(seed,events,users,ids,rep,grammar,lexical):
    au,reg,o,evidence,frames,kw,train,qualified=data(None,seed,events,users,ids,rep,grammar,lexical)
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));support=set(map(str,u[23:25]));held=u[25:];inv={r.group:r for r in frames.rows};charts={(c.state,c.goal):c for c in o.charts}
    observations=[]
    for r in qualified:
        if inv[r['cg'][0]].participant not in support:continue
        proof=resolve(au,r['receipt'],r['request'],r['cg'],r['tg'],expected_receipt=r['receipt'].digest(),**kw);assert proof is not None
        current,x=au._physical(inv[r['cg'][0]].raw)
        # Match the actual proof-qualified field to current chart, not label.
        targets=[c.goal for c in o.charts if c.state==current and tuple(map(float,c.predict(x)))==proof.vector]
        if len(targets)!=1:continue
        observations.append((r,targets[0],proof.source_pins))
    # Learns distributed source-qualified cue prototype, not lookup from
    # lexical string to named semantic identity. Existing lexical map frozen.
    P=rng.choice((-1.,1.),size=(512,64))/np.sqrt(512.)
    def emb(q):return unit(P@np.asarray(rep[q]))
    q_by_ids={v:k for k,v in ids.items()}
    def field(rows,mode):
        f={}
        for i,(r,s,proof) in enumerate(rows):
            zz=s if mode=='matched' else tuple(sorted(GOALS))[(tuple(sorted(GOALS)).index(s)+1)%3]
            q=q_by_ids[r['request']];f.setdefault(zz,[]).append(emb(q))
        return {s:unit(np.sum(v,axis=0)) for s,v in f.items()}
    def predict(q,f):
        if not f or grammar[q]!='positive':return None
        x=emb(q);z=sorted(((float(x@v),s) for s,v in f.items()),reverse=True)
        return z[0][1],z[0][0]-(z[1][0] if len(z)>1 else -1.),z[0][0]
    maps={m:field(observations,m) for m in ('matched','mispaired')}
    gates={}
    for mode,f in maps.items():
        # CAL negatives are not training observations; select only a strict
        # lower support bound against known unsupported phrases. No HELD.
        bad=[predict(q,f) for q in CAL_BAD];max_bad=max((z[2] for z in bad if z is not None),default=-1.)
        gates[mode]=float(np.nextafter(max_bad,np.inf))
    def physical(p,a):
        src=events[p,a]['source'];s,t=STATES[a]
        current,x=au._physical(inv[src].raw)
        repeat=next(a0 for a0,(s0,t0) in STATES.items() if s0==s and a0!=a);other,_=au._physical(inv[events[p,repeat]['source']].raw)
        return current if current is not None and current==other else None
    def goal(q,mode):
        base=lexical(q)
        if base is not None:return base
        if mode=='base':return None
        m,policy=mode.split('_');z=predict(q,maps[m])
        if z is None:return None
        if policy=='exact':return z[0] if z[2]>=1-1e-10 and z[1]>1e-8 else None
        return z[0] if z[2]>=gates[m] and z[1]>1e-8 else None
    result={}
    for mode in ('base','matched_exact','matched_cal','mispaired_exact','mispaired_cal'):
        by={}
        for kind,index in [('seen',0),('anchor',5),('observed_form',6),('unseen',0),('same_state',6),('unsupported',0)]:
            k=dict(total=0,correct=0,wrong=0,refused=0)
            for p in held:
                for a,(b,g) in STATES.items():
                    cur=physical(p,a)
                    if kind=='unsupported':qs=HELD_BAD
                    elif kind=='same_state':qs=(GOALS[b][index],)
                    elif kind=='unseen':qs=NEW[g]
                    else:qs=(GOALS[g][index],)
                    for q in qs:
                        k['total']+=1;z=goal(q,mode)
                        if (cur,z) not in charts:k['refused']+=1;continue
                        good=kind not in ('same_state','unsupported') and (cur,z)==(b,g);k['correct']+=int(good);k['wrong']+=int(not good)
            by[kind]=k
        result[mode]=by
    # Explicitly test source retirement using complete observed transcript,
    # including refused observation. Only dependent contribution withdrawn.
    lifecycle=dict(stale=0,dependent_removed=0,unrelated_exact=0,fields_unchanged=0)
    if observations:
        target=observations[0][0]['tg'][0];f=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=f.digest());new=DemonstrationAuthority(o,reg,evidence,f,**{k:v for k,v in nk.items() if k!='min_participants'})
        remaining=[]
        for r,s,proof in observations:
            assert resolve(new,r['receipt'],r['request'],r['cg'],r['tg'],expected_receipt=r['receipt'].digest(),**nk) is None;lifecycle['stale']+=1
            if target in r['tg']:lifecycle['dependent_removed']+=1
            else:
                # A refreshed independently issued proof must use the new source PIN.
                from .demonstration_transcript import admit
                rr=admit(new,r['request'],r['cg'],r['tg'],**nk)
                assert rr is not None and rr.field==r['receipt'].field and rr.proof==r['receipt'].proof
                remaining.append((r,s,proof));lifecycle['unrelated_exact']+=1
        updated=field(remaining,'matched');affected={s for r,s,_ in observations if target in r['tg']}
        for s,z in maps['matched'].items():
            if s not in affected:assert np.array_equal(updated[s],z);lifecycle['fields_unchanged']+=1
    return dict(seed=seed,participants={'support_current':len(support),'held_current':len(held)},observations=len(observations),observed_categories=len(maps['matched']),observed_form_count=len({r['request'] for r,s,p in observations}),coverage=result,cal_negative_ceiling=gates,lifecycle=lifecycle)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets,extra=tuple(q for v in NEW.values() for q in v));events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151,180101,180111,180121,180131,180141,180151):
        z=run(seed,events,users,ids,rep,grammar,lexical);rows.append(z);print(seed,z['observations'],z['coverage']['matched_exact']['observed_form'],flush=True)
    a.out.write_text(json.dumps(dict(scope='acquire new lexical geometry after active source-observed clarification; separate current support and held participants; actual numeric BPE projection+bipolar HDC prototypes; observed phrase and unseen form separate',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,operator=info,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
