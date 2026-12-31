"""M43 actual HAPT subject-disjoint conditional effect charts; source-label
batches and authored BPE aliases, current measured before state provided.
Same physical source rows for conditional/mean comparators. No hidden target
class in read beyond learned alias. Reuse M42 splits for paired comparison,
fresh additional splits of same participants for replication, not new cohort.
"""
from pathlib import Path
import argparse,json,time,statistics
import numpy as np
from .benchmark_hapt_effects import load,vector,HAPT_SHA,PHRASES,BEFORE
from .conditional_chart import ConditionalOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .benchmark_scope_operator import Native,ASSETS

def run(seed,width,mode,events,users,n,cue_eval=False,prepared_mode=False,witnessed_mode=False,state_gate_eval=False,coupled_gate_eval=False):
    rng=np.random.default_rng(seed);users=list(rng.permutation(users));splits={'gf':users[:8],'gc':users[8:16],'lf':users[16:20],'lc':users[20:24],'held':users[24:]};keys={a:tuple(n.ids(w)) for a,w in PHRASES.items()};cache={}
    for user in users:
        for activity in PHRASES:
            r=events[user,activity];before=r['before'];after=r['after'] if mode=='boundary_state' else r['motion'];cache[user,activity]=(r['source'],vector(before,before,width,mode),vector(after,before,width,mode))
    def raw(part,activity,lex=False):
        rows=[]
        for u in splits[part]:
            g,b,a=cache[u,activity];rows.append(Observation(g,keys[activity],b,a) if lex else Pair(g,b,a))
        return rows
    o=ConditionalOwner(width);chart_labels={};geometry={};raw_means={};lex_means={};oracle={};registry=None
    if witnessed_mode:
        from .witnessed_conditional import issue_registry,acquire_witnessed
        # All rows are derived from independently pinned HAPT archive and
        # observed annotation; no HELD row enters this registry.
        records=[]
        for a,k in keys.items():
            for part in ('gf','gc','lf','lc'):
                records.extend((r.group,r.digest(),k) for r in raw(part,a,part.startswith('l')))
        registry=issue_registry(HAPT_SHA,records)
    for a in PHRASES:
        f,c=raw('gf',a),raw('gc',a);lf,lc=raw('lf',a,True),raw('lc',a,True);raw_means[a]=np.mean([v.delta() for v in f],axis=0);lex_means[a]=np.mean([v.delta() for v in lf],axis=0)
        if witnessed_mode:
            fresh,status,novel=acquire_witnessed(o,registry,f,c,lf,lc,expected_owner=o.digest(),expected_registry=registry.digest())
        else:fresh=o.acquire(f,c,expected_digest=o.digest());status=None;novel=None
        new=len(fresh.active_charts())>len(o.active_charts());o=fresh
        if new:chart_labels[o.active_charts()[-1].identity]=a
        geometry[a]=dict(acquired=new,chart_mode=o.active_charts()[-1].mode if new else None,cal_error=o.active_charts()[-1].fit_cal_loss if new else None)
        if witnessed_mode:geometry[a].update(witness_status=status,physically_novel=novel)
        # Stronger baseline: independent chart per known event label, without
        # inter-chart novelty/alias confusion gate (not an autonomous read).
        direct=ConditionalOwner(width);direct=direct.acquire(f,c,expected_digest=direct.digest());oracle[a]=direct.active_charts()[0] if direct.active_charts() else None
    # Alias bind after all charts available, not incremental early competitor
    # omission. Both choices see declared observations disjoint from geometry.
    if not witnessed_mode:
        for a,k in keys.items():o=o.bind(k,raw('lf',a,True),raw('lc',a,True),expected_digest=o.digest())
    held=[(a,b,np.asarray(t)-np.asarray(b)) for u in splits['held'] for a in PHRASES for g,b,t in (cache[u,a],)]
    def score(p,t):return float(np.linalg.norm(p-t)/max(np.linalg.norm(t),1e-12)),float(p@t/max(np.linalg.norm(p)*np.linalg.norm(t),1e-12))
    def scoreall(rows):return dict(count=len(rows),relative_error=float(np.mean([x[0] for x in rows])) if rows else None,cosine=float(np.mean([x[1] for x in rows])) if rows else None,good_shape=sum(e<=.5 and c>=.75 for e,c in rows))
    p=o.digest();stats={};coverage={};known={a for a in PHRASES if any(v.key==keys[a] for v in o.active_aliases())};binding_correct=sum(chart_labels.get(v.chart)==a for v in o.active_aliases() for a,k in keys.items() if v.key==k)
    for label,strict in (('conditional',True),('conditional_unguarded',False)):
        scores=[];same=[];oracle_same=[];known_wrong=0
        for a,b,t in held:
            v=o.predict(keys[a],b,expected_digest=p,strict=strict)
            if v.vector is None:continue
            scores.append(score(np.asarray(v.vector),t));same.append(score(raw_means[a],t));ch=oracle[a]
            if ch is not None:oracle_same.append(score(ch.predict_unchecked(b),t))
        stats[label]=scoreall(scores);stats[label]['raw_mean_same_gate']=scoreall(same);stats[label]['oracle_chart_same_gate']=scoreall(oracle_same)
    stats['raw_mean']=scoreall([score(raw_means[a],t) for a,b,t in held]);stats['lex_mean']=scoreall([score(lex_means[a],t) for a,b,t in held]);stats['direct_label_chart']=scoreall([score(oracle[a].predict_unchecked(b),t) for a,b,t in held if oracle[a] is not None])
    cross_accept=cross_total=0
    for u in splits['held']:
        for a in known:
            for k in PHRASES:
                if BEFORE[a]==BEFORE[k]:continue
                b=cache[u,k][1];cross_total+=1;cross_accept+=int(o.predict(keys[a],b,expected_digest=p).vector is not None)
    revoked_missing=protected=0
    if o.active_aliases():
        alias=o.active_aliases()[0];chart=next(c for c in o.active_charts() if c.identity==alias.chart);group=next(g for g,s in o.inventory if s==chart.evidence[0]);rev=o.revoke(group,expected_digest=p)
        for a,b,t in held:
            before=o.predict(keys[a],b,expected_digest=p);after=rev.predict(keys[a],b,expected_digest=rev.digest())
            if before.vector is not None:
                q=next(v for v in o.active_aliases() if v.key==keys[a]);revoked_missing+=int(q.chart==chart.identity and after.vector is None);protected+=int(q.chart!=chart.identity and before==after)
    extra={}
    if state_gate_eval:
        from .conditional_context_gate import fit as fit_state,issue_registry as issue_state_registry,read as state_read
        sr=[];sf=[];sc=[];inventory=dict(o.inventory)
        for a,k in keys.items():
            # Derived state context from observed dataset annotation; not a new
            # independent source. Only current geometry receipts retained.
            for part,target in (('gf',sf),('gc',sc)):
                for r in raw(part,a):
                    if inventory.get(r.group)==r.digest():target.append(r);sr.append((r.group,r.digest(),str(BEFORE[a])))
        sreg=issue_state_registry(HAPT_SHA,sr,tuple((k,str(BEFORE[a])) for a,k in keys.items()));state_gate=fit_state(o,sreg,sf,sc,expected_owner=p,expected_registry=sreg.digest());statepin=state_gate.digest();extra['state_gate_models']=[k for k,pos,neg,t in state_gate.models]
    if coupled_gate_eval:
        from .coupled_sensor_state import issue_registry as issue_frame_registry,fit as fit_frame,read as coupled_read,frame_pin
        frecs=[];ff=[];fc=[];inventory=dict(o.inventory)
        for a,k in keys.items():
            for part,target in (('gf',ff),('gc',fc)):
                for user,r in zip(splits[part],raw(part,a)):
                    if inventory.get(r.group)!=r.digest():continue
                    measured=events[user,a]['before'];target.append((r,measured));frecs.append((r.group,r.digest(),frame_pin(measured),str(BEFORE[a])))
        freg=issue_frame_registry(HAPT_SHA,frecs,tuple((k,str(BEFORE[a])) for a,k in keys.items()))
        cgate=fit_frame(o,freg,ff,fc,mode,expected_owner=p,expected_registry=freg.digest());cgpin=cgate.digest();extra['coupled_models']=[k for k,pos,neg,t in cgate.models]
    if cue_eval:
        from .conditional_cue import fit
        from .cue_intervention import CueObservation
        from .benchmark_scope_operator import NAMES
        from .benchmark_bpe_geometry_acquisition import feature
        from .local_dendritic_intervention import unit
        from .benchmark_hapt_effects import OOD
        names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));pools={s:names[i*30:(i+1)*30] for i,s in enumerate(('fit','cal','held'))};cachecue={}
        def cue(k,part,context):
            if k not in cachecue:cachecue[k]=np.asarray(feature(n.views(k),'position_map'))
            a,b=rng.choice(pools[part],size=2,replace=False);nu=np.asarray(feature(n.views(n.ids(a)+n.ids(b)),'position_map'));return tuple(map(float,unit(cachecue[k]+context*nu)))
        extra['cue']={}
        for context in (.25,.70):
            f=[];c=[];j=0;good=wrong=refused=false=0;actual=[];protected=missing=0;theta_exact=True
            if known:
                for a in sorted(known):
                    for _ in range(4):j+=1;f.append(CueObservation(f'cue-fit:{j}',cue(keys[a],'fit',context),keys[a]));c.append(CueObservation(f'cue-cal:{j}',cue(keys[a],'cal',context),keys[a]))
                for w in OOD[::2]:j+=1;c.append(CueObservation(f'cue-neg:{j}',cue(tuple(n.ids(w)),'cal',context),None))
                router=fit(o,f,c,expected_owner=p);rp=router.digest();observations=[]
                for a,b,t in held:
                    q=cue(keys[a],'held',context);v=router.read(o,q,b,expected_owner=p,expected_digest=rp);observations.append((a,b,q,v))
                    if v.vector is None:refused+=1
                    elif router.numeric.route(q)==keys[a] and v.vector==o.predict(keys[a],b,expected_digest=p).vector:good+=1;actual.append(score(np.asarray(v.vector),t))
                    else:wrong+=1
                for w in OOD[1::2]:
                    for _,b,t in held[:5]:false+=int(router.read(o,cue(tuple(n.ids(w)),'held',context),b,expected_owner=p,expected_digest=rp).vector is not None)
                rr=router.refresh(o,rev,expected_old=p,expected_new=rev.digest(),expected_digest=rp);theta_exact=rr.theta()==router.theta()
                for a,b,q,before in observations:
                    if before.vector is None:continue
                    after=rr.read(rev,q,b,expected_owner=rev.digest(),expected_digest=rr.digest());k=router.numeric.route(q);binding=next(x for x in o.active_aliases() if x.key==k);missing+=int(binding.chart==chart.identity and after.vector is None);protected+=int(binding.chart!=chart.identity and after==before)
                if state_gate_eval and context==.25:
                    sg_good=sg_wrong=sg_refused=0;sg_shape=[];before_cross=after_cross=cross_total=0;before_known=0
                    for a,b,q,v in observations:
                        after=state_read(o,router,state_gate,q,b,expected_owner=p,expected_cue=rp,expected_gate=statepin)
                        before_known+=int(v.vector is not None)
                        if after.vector is None:sg_refused+=1
                        elif router.numeric.route(q)==keys[a]:sg_good+=1
                        else:sg_wrong+=1
                    for u in splits['held']:
                        for a in PHRASES:
                            q=cue(keys[a],'held',context);other=[]
                            for k in PHRASES:
                                if BEFORE[k]!=BEFORE[a] and BEFORE[k] not in [BEFORE[z] for z in other]:other.append(k)
                            for k in other:
                                b=cache[u,k][1];cross_total+=1;v=router.read(o,q,b,expected_owner=p,expected_digest=rp);after=state_read(o,router,state_gate,q,b,expected_owner=p,expected_cue=rp,expected_gate=statepin);before_cross+=int(v.vector is not None);after_cross+=int(after.vector is not None)
                    extra['state_guard']=dict(known_good=sg_good,wrong=sg_wrong,refused=sg_refused,before_known=before_known,cross_before=before_cross,cross_after=after_cross,cross_total=cross_total)
                if coupled_gate_eval and context==.25:
                    good2=wrong2=refused2=cross2=basecross=statecross=ct=0;parity=0;stategood=0;stale=0
                    heldraw=[events[u,a]['before'] for u in splits['held'] for a in PHRASES]
                    for (a,b,q,v),measured in zip(observations,heldraw):
                        ca=coupled_read(o,router,cgate,q,measured,expected_owner=p,expected_cue=rp,expected_gate=cgpin,expected_registry=freg.digest())
                        old=state_read(o,router,state_gate,q,b,expected_owner=p,expected_cue=rp,expected_gate=statepin)
                        stategood+=int(old.vector is not None and router.numeric.route(q)==keys[a])
                        if ca.vector is None:refused2+=1
                        elif router.numeric.route(q)==keys[a]:good2+=1;parity+=int(ca.vector==v.vector)
                        else:wrong2+=1
                        stale+=int(coupled_read(rev,rr,cgate,q,measured,expected_owner=rev.digest(),expected_cue=rr.digest(),expected_gate=cgpin,expected_registry=freg.digest()).status=='foreign_generation')
                    for u in splits['held']:
                        for a in PHRASES:
                            q=cue(keys[a],'held',context);other=[]
                            for k in PHRASES:
                                if BEFORE[k]!=BEFORE[a] and BEFORE[k] not in [BEFORE[z] for z in other]:other.append(k)
                            for k in other:
                                b=cache[u,k][1];measured=events[u,k]['before'];ct+=1
                                basecross+=int(router.read(o,q,b,expected_owner=p,expected_digest=rp).vector is not None)
                                statecross+=int(state_read(o,router,state_gate,q,b,expected_owner=p,expected_cue=rp,expected_gate=statepin).vector is not None)
                                cross2+=int(coupled_read(o,router,cgate,q,measured,expected_owner=p,expected_cue=rp,expected_gate=cgpin,expected_registry=freg.digest()).vector is not None)
                    extra['coupled_guard']=dict(good=good2,wrong=wrong2,refused=refused2,state_good=stategood,matched_vector=parity,base_cross=basecross,state_cross=statecross,coupled_cross=cross2,cross_total=ct,stale_rejected=stale)
                if prepared_mode:
                    from .prepared_conditional import prepare
                    qs=tuple((q,b) for a,b,q,v in observations)+tuple((cue(tuple(n.ids(w)),'held',context),b) for w in OOD[1::2] for a,b,t in held[:5]);t=time.perf_counter();direct=tuple(router.read(o,q,b,expected_owner=p,expected_digest=rp) for q,b in qs);dt=time.perf_counter()-t
                    t=time.perf_counter();plan=prepare(o,router,expected_owner=p,expected_cue=rp);pp=plan.digest();ct=time.perf_counter()-t;times=[]
                    for _ in range(5):
                        t=time.perf_counter();fast=plan.read_many(qs,expected_owner=p,expected_cue=rp,expected_plan=pp);times.append(time.perf_counter()-t);assert fast==direct
                    med=statistics.median(times);assert all(v.status=='foreign_generation' for v in plan.read_many(qs,expected_owner=rev.digest(),expected_cue=rp,expected_plan=pp));extra.setdefault('prepared',{})[str(context)]=dict(exact=5*len(qs),stale_refused=len(qs),direct_s=dt,prepare_s=ct,batch_s=med,speedup=dt/med,including_compile=dt/(ct+med))
            else:refused=len(held)
            extra['cue'][str(context)]=dict(good=good,wrong=wrong,refused=refused,ood_accept=false,ood=15,held_shape=scoreall(actual),revoked_missing=missing,protected_exact=protected,theta_exact=theta_exact)
    return dict(**extra,seed=seed,width=width,mode=mode,split_subjects={k:list(map(int,v)) for k,v in splits.items()},held_count=len(held),charts=len(o.active_charts()),known_actions=sorted(known),binding_correct=int(binding_correct),geometry=geometry,stats=stats,cross_before_accept=cross_accept,cross_before_total=cross_total,revoked_missing=revoked_missing,protected_exact=protected)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);rows=[]
    for seed in (42101,42109,42121,43101,43109,43121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for mode in ('boundary_state','raw_motion','relative_motion'):
                r=run(seed,width,mode,events,users,n);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='real raw HAPT participant-disjoint conditional effect chart, before-state provided, observed BPE annotation aliases',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
