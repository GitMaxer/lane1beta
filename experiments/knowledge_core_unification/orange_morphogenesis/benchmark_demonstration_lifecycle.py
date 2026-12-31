"""M173 source-current demonstrated candidate, actual held HAPT before frames.
M174 repeat current state / adaptive physically qualified demo collection.
The simulator supplies additional actual pre-windows of requested posture.
They are contextual repeats, not a contemporaneous second sensor stream.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,vector
from .benchmark_hapt_directed_roles import STATES
from .benchmark_corpus_directed_prediction import GOALS,CAL_BAD,HELD_BAD
from .benchmark_scope_operator import Native
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_goal_operator_guard import data,FIT_WORDS,CAL_WORDS,POSITIVES
from .goal_operator_guard import fit
from .goal_context_owner import state_source,transition_source,negative_source,issue_registry,build,frame
from .active_demonstration_authority import observe,register,retire,DemonstrationAuthority
from .numeric_leaf_support import threshold,qualify
from .cue_grounded_refinement import relmse

def prepare(assets,extra=()):
    n=Native(assets,148101);phrases=tuple(sorted(set(q for v in GOALS.values() for q in v)|set(CAL_BAD)|set(HELD_BAD)|set(extra)))
    ids={q:tuple(n.ids(q)) for q in phrases};rep={q:np.asarray(feature(n.views(ids[q]),'position_map')) for q in phrases}
    f=data(n,'fit',FIT_WORDS);c=data(n,'cal',CAL_WORDS);model=fit([r[0] for r in f],[r[0] for r in c],length=False)
    counts={j:sum(r.observed=='positive' and jj==j and model.predict(r.views)=='positive' for r,_,jj in c) for j in range(len(POSITIVES))}
    wrapper=POSITIVES[max(counts,key=lambda j:(counts[j],-j))]
    grammar={q:model.predict(n.views(n.ids(wrapper.format(a=q)))) for q in phrases}
    assert n.pins()==n.initial
    def lex(q):
        if grammar[q]!='positive':return None
        a=set(ids[q]);s={k:max(len(a&set(ids[v]))/max(1,len(a|set(ids[v]))) for v in z[:3]) for k,z in GOALS.items()}
        r=sorted(s,key=lambda k:(s[k],k),reverse=True);return r[0],s[r[0]]-s[r[1]],s[r[0]]
    cal=[]
    for s,forms in GOALS.items():
        for q in forms[3:5]:
            z=lex(q)
            if z is not None:cal.append((z[1],z[2],int(z[0]==s)))
    for q in CAL_BAD:
        z=lex(q)
        if z is not None:cal.append((z[1],z[2],0))
    gate=threshold(cal)
    def lexical(q):
        z=lex(q);return z[0] if z is not None and qualify(gate,z[1],z[2]) else None
    return ids,rep,grammar,lexical,dict(wrapper=wrapper,wrapper_cal_support=counts,token_gate=gate)
def run(seed,events,users,ids,rep,grammar,lexical,*,transcript=False):
    rng=np.random.default_rng(seed);u=list(rng.permutation(users));parts={'state_fit':u[:6],'state_cal':u[6:10],'transition_fit':u[10:16],'transition_cal':u[16:20],'demo':u[20:23],'held':u[23:]}
    rows=[];obs=[]
    for role in ('state_fit','state_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];forms=GOALS[b][:3] if role=='state_fit' else GOALS[b][3:5]
                rows.append(state_source(ev['source'],str(p),role,b,ev['before'],[rep[q] for q in forms]))
    for role in ('transition_fit','transition_cal'):
        for p in parts[role]:
            for a,(b,g) in STATES.items():
                ev=events[p,a];rows.append(transition_source(ev['source'],str(p),role,b,g,ev['before'],ev['after']))
    for q in CAL_BAD:rows.append(negative_source('authored:'+q,rep[q]))
    reg=issue_registry(HAPT_SHA,rows);rp=reg.digest();o=build(reg,rows,256,expected_registry=rp);op=o.digest()
    for part,role in [('demo','demonstration'),('held','current')]:
        for p in parts[part]:
            for a in STATES:
                ev=events[p,a];obs.append(observe(ev['source'],str(p),role,ev['before']))
    frames=register(HAPT_SHA,obs);kw=dict(expected_owner=op,expected_registry=rp,expected_frames=frames.digest());au=DemonstrationAuthority(o,reg,rows,frames,**kw)
    inv={r.group:r for r in frames.rows};physical={k:au._physical(r.raw) for k,r in inv.items()};charts={(c.state,c.goal):c for c in o.charts}
    # M173: exact source-qualified candidate using one fixed demo (no
    # adaptive selection). Every admitted result independently requalified.
    receipts=[];counters=dict(cases=0,admitted=0,correct=0,wrong=0,exact=0,changed_request_rejected=0,changed_demo_rejected=0,stale_rejected=0,affected_refused=0,unrelated_exact=0)
    for p in parts['held']:
        for a,(b,g) in STATES.items():
            src=events[p,a]['source'];q=GOALS[g][6];da=next(a0 for a0,(b0,g0) in STATES.items() if b0==g);ds=events[parts['demo'][0],da]['source'];counters['cases']+=1
            r=au.admit(ids[q],src,(ds,),**kw)
            pc,x=physical[src];dc,_=physical[ds];chart=charts.get((pc,dc))
            if chart is None:
                assert r is None;continue
            assert r is not None and r.field==tuple(map(float,chart.predict(x)))
            z=au.resolve(r,ids[q],src,(ds,),expected_receipt=r.digest(),**kw);assert z is not None and not z.execution_permitted and z.vector==r.field
            counters['admitted']+=1;counters['correct']+=int((pc,dc)==(b,g));counters['wrong']+=int((pc,dc)!=(b,g));counters['exact']+=1
            assert au.resolve(r,ids[q]+(0,),src,(ds,),expected_receipt=r.digest(),**kw) is None;counters['changed_request_rejected']+=1
            assert au.resolve(r,ids[q],src,(ds,ds),expected_receipt=r.digest(),**kw) is None;counters['changed_demo_rejected']+=1
            receipts.append((r,q,src,ds))
    if receipts:
        target=receipts[0][3];f=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=f.digest());new=DemonstrationAuthority(o,reg,rows,f,**nk)
        for r,q,src,ds in receipts:
            assert new.resolve(r,ids[q],src,(ds,),expected_receipt=r.digest(),**nk) is None;counters['stale_rejected']+=1
            rr=new.admit(ids[q],src,(ds,),**nk)
            if ds==target:assert rr is None;counters['affected_refused']+=1
            else:assert rr is not None and rr.field==r.field and rr.proof==r.proof;counters['unrelated_exact']+=1
    # M174: compare current repeat agreement and adaptive source-selective
    # demonstration acquisition. Repeat windows are externally supplied
    # observations, chosen by recorded posture role, not inferred labels.
    arms=('passive','one_fixed','two_fixed','adaptive1','adaptive2','repeat_passive','repeat_adaptive1','repeat_adaptive2')
    result={};transcript_counts=dict(checked=0,admitted=0,correct=0,wrong=0,exact=0,refused=0,changed_request_rejected=0,changed_transcript_rejected=0,stale_rejected=0,affected_refused=0,unrelated_exact=0);transcript_receipts=[]
    if transcript:
        from .demonstration_transcript import admit as admit_transcript,resolve as resolve_transcript
    for arm in arms:
        by_kind={}
        for kind,index in [('seen',0),('anchor',5),('synonym',6),('same_state',6),('unsupported',0),('mispaired',6),('mixed',6),('wrong_current_repeat',6)]:
            k=dict(total=0,correct=0,wrong=0,refused=0,current_queries=0,demo_queries=0,wrong_sign=0);err=[];oracle=[]
            for p in parts['held']:
                for a,(b,g) in STATES.items():
                    ev=events[p,a];src=ev['source'];cur,x=physical[src];repeat=arm.startswith('repeat_');mode=arm.removeprefix('repeat_')
                    ask_current=0;repeat_src=None
                    if repeat and cur is not None:
                        # Two distinct before windows from the same participant.
                        b2=g if kind=='wrong_current_repeat' else b
                        a2=next(a0 for a0,(s,t) in STATES.items() if s==b2 and a0!=a)
                        ask_current=1;repeat_src=events[p,a2]['source'];other=physical[repeat_src][0]
                        if other!=cur:cur=None
                    if kind=='unsupported':cases=[(q,None) for q in HELD_BAD]
                    elif kind=='same_state':cases=[(GOALS[b][index],b)]
                    elif kind=='mispaired':cases=[(GOALS[g][index],next(s for s in GOALS if s not in (b,g)))]
                    else:cases=[(GOALS[g][index],g)]
                    for q,desired in cases:
                        k['total']+=1;k['current_queries']+=ask_current
                        tok=lexical(q);goal=tok if cur is not None and grammar[q]=='positive' else None;count=0;trace=[]
                        if cur is not None and grammar[q]=='positive' and tok is None and mode!='passive' and desired is not None:
                            n=2 if mode.endswith('2') or mode=='two_fixed' else 1
                            qualified=[];conflict=False;limit=n if mode.endswith('_fixed') else len(parts['demo'])
                            for i,person in enumerate(parts['demo'][:limit]):
                                s=next(s for s in GOALS if s not in (b,g)) if kind=='mixed' and i==1 else desired
                                aa=[a0 for a0,(s0,t0) in STATES.items() if s0==s]
                                for a0 in aa[:1 if mode.endswith('_fixed') else 2]:
                                    count+=1;ds=events[person,a0]['source'];trace.append(ds);dd=physical[ds][0]
                                    if dd is None:continue
                                    if qualified and dd!=qualified[0]:conflict=True
                                    qualified.append(dd);break
                                if conflict or len(qualified)>=n:break
                            if not conflict and len(qualified)>=n:goal=qualified[0]
                        k['demo_queries']+=count
                        chart=charts.get((cur,goal))
                        if transcript and arm=='repeat_adaptive2' and tok is None and trace:
                            transcript_counts['checked']+=1;tg=tuple(trace);cg=(src,repeat_src)
                            tr=admit_transcript(au,ids[q],cg,tg,min_participants=2,**kw)
                            if chart is None:
                                assert tr is None;transcript_counts['refused']+=1
                            else:
                                assert tr is not None and tr.field==tuple(map(float,chart.predict(x)))
                                pr=resolve_transcript(au,tr,ids[q],cg,tg,expected_receipt=tr.digest(),min_participants=2,**kw)
                                assert pr is not None and not pr.execution_permitted and pr.vector==tr.field
                                transcript_counts['admitted']+=1;transcript_counts['exact']+=1;good=(cur,goal)==(b,g) and kind not in ('same_state','unsupported')
                                transcript_counts['correct']+=int(good);transcript_counts['wrong']+=int(not good)
                                assert resolve_transcript(au,tr,ids[q]+(0,),cg,tg,expected_receipt=tr.digest(),min_participants=2,**kw) is None
                                transcript_counts['changed_request_rejected']+=1
                                assert resolve_transcript(au,tr,ids[q],cg,tg[:-1],expected_receipt=tr.digest(),min_participants=2,**kw) is None
                                transcript_counts['changed_transcript_rejected']+=1;transcript_receipts.append((tr,q,cg,tg))
                        if chart is None:k['refused']+=1;continue
                        good=kind not in ('same_state','unsupported') and (cur,goal)==(b,g);k['correct']+=int(good);k['wrong']+=int(not good)
                        if kind not in ('same_state','unsupported'):
                            y=np.asarray(vector(ev['after'],ev['before'],256,'boundary_state'))-x;pred=chart.predict(x);err.append(float(relmse(pred,y)));oracle.append(float(relmse(charts[b,g].predict(x),y)));k['wrong_sign']+=int(pred@y<=0)
            k['relative_mse']=float(np.mean(err)) if err else None;k['oracle_same_coverage']=float(np.mean(oracle)) if oracle else None;by_kind[kind]=k
        result[arm]=by_kind
    if transcript_receipts:
        # Prefer retiring a qualification-refused observation if present.
        target=next((g for _,_,_,t in transcript_receipts for g in t if physical[g][0] is None),transcript_receipts[0][3][0])
        f=retire(frames,target,expected=kw['expected_frames']);nk=dict(kw,expected_frames=f.digest());new=DemonstrationAuthority(o,reg,rows,f,**nk)
        for tr,q,cg,tg in transcript_receipts:
            assert resolve_transcript(new,tr,ids[q],cg,tg,expected_receipt=tr.digest(),min_participants=2,**nk) is None
            transcript_counts['stale_rejected']+=1;rr=admit_transcript(new,ids[q],cg,tg,min_participants=2,**nk)
            if target in tg:assert rr is None;transcript_counts['affected_refused']+=1
            else:assert rr is not None and rr.field==tr.field and rr.proof==tr.proof;transcript_counts['unrelated_exact']+=1
        transcript_counts['retired_was_unqualified']=physical[target][0] is None
    return dict(seed=seed,participants={r:len(p) for r,p in parts.items()},lifecycle=counters,repeated=result,transcript=transcript_counts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--transcript',action='store_true');a=p.parse_args()
    ids,rep,grammar,lexical,info=prepare(a.assets);events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed in (171101,171111,171121,171131,171141,171151):
        z=run(seed,events,users,ids,rep,grammar,lexical,transcript=a.transcript);rows.append(z);print(seed,z['lifecycle'],z['transcript'],flush=True)
    a.out.write_text(json.dumps(dict(scope='actual independent HAPT before-frame observation authority, lexical BPE request bound but not interpreted by authority; repeated context windows simulated; held future audit only',source='https://doi.org/10.24432/C54G7M',hapt_sha=HAPT_SHA,operator=info,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
