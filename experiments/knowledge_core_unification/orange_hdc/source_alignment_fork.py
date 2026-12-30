"""Select actual source-prelude geometry on TRAIN only; held read after freeze."""
import torch,math
from native_flat_scope import require,pin,t_sha
from native_identity_map import NativeIdentityMAP
from source_alignment_prep import AlignmentPrep
from receipt_serialization import equal
from relation_acquisition import A,AH,B,BH
def select(reference,candidates,groups):
    require(set(reference)==set(groups)and set(candidates)=={0,1,2,3}and all(set(v)==set(reference)for v in candidates.values()),'fixed TRAIN geometry panel only')
    choice={};detail=[]
    for key in sorted(set(groups.values())):
        members=[s for s,g in groups.items()if g==key];scores=[]
        for dose,rows in candidates.items():
            ds=[]
            for s in members:
                z=rows[s];r=reference[s]
                if not(z['eventful']and z['qualified']and r['eventful']):break
                u=torch.tensor(z['feature'],dtype=torch.float32);v=torch.tensor(r['feature'],dtype=torch.float32);require(t_sha(u)==z['feature_sha']and t_sha(v)==r['feature_sha'],'actual native TRAIN feature byte proof')
                ds.append(float(((u-v).double().square().sum()/v.double().square().sum().clamp_min(1e-12))))
            if len(ds)==len(members):scores.append((sum(ds)/len(ds),dose))
        best=min(scores)if scores else (None,0);choice[key]=best[1];detail.append(dict(key=key,members=members,candidates=[dict(dose=k,distance=d)for d,k in scores],chosen=best[1],distance=best[0]))
    return choice,detail
def select_score(reference,candidates,groups,W):
    require(set(reference)==set(groups)and set(candidates)=={0,1,2,3}and all(set(v)==set(reference)for v in candidates.values()),'fixed TRAIN score-space panel only')
    require(W.ndim==2 and W.dtype==torch.float32 and W.device.type=='cpu'and W.is_contiguous(),'fixed exact native projector')
    p0=t_sha(W);choice={};detail=[]
    for key in sorted(set(groups.values())):
        members=[s for s,g in groups.items()if g==key];scores=[]
        for dose,rows in candidates.items():
            ds=[]
            for s in members:
                z=rows[s];r=reference[s]
                if not(z['eventful']and z['qualified']and r['eventful']):break
                u=torch.tensor(z['feature'],dtype=torch.float32);v=torch.tensor(r['feature'],dtype=torch.float32)
                require(t_sha(u)==z['feature_sha']and t_sha(v)==r['feature_sha'],'actual source TRAIN feature proof')
                a=u@W;b=v@W
                require(t_sha(a)==z['scores_sha']and t_sha(b)==r['scores_sha'],'actual complete native frozen score proof')
                ds.append(float((a-b).double().square().sum()/b.double().square().sum().clamp_min(1e-12)))
            if len(ds)==len(members):scores.append((sum(ds)/len(ds),dose))
        best=min(scores)if scores else (None,0);choice[key]=best[1];detail.append(dict(key=key,members=members,candidates=[dict(dose=k,distance=d)for d,k in scores],chosen=best[1],distance=best[0]))
    require(t_sha(W)==p0,'exact frozen W after train selection')
    return choice,detail
def winner_gap_shadow(reference,candidates,groups,W,score_choice,eos_col=50256):
    require(set(reference)==set(groups)and set(candidates)=={0,1,2,3}and all(set(v)==set(reference)for v in candidates.values()),'fixed TRAIN shadow candidates only')
    require(W.ndim==2 and W.dtype==torch.float32 and W.device.type=='cpu'and W.is_contiguous()and type(eos_col)is int and 0<=eos_col<W.shape[1],'exact shadow vocabulary')
    pin0=t_sha(W);result=[]
    for key in sorted(set(groups.values())):
      members=[s for s,g in groups.items()if g==key];table=[];feasible=[]
      for dose,rows in sorted(candidates.items()):
        entries=[]
        for sid in members:
          z=rows[sid];r=reference[sid]
          if not(z['eventful']and z['qualified']and r['eventful']):entries.append(dict(source=sid,status='not_qualified'));continue
          u=torch.tensor(z['feature'],dtype=torch.float32);v=torch.tensor(r['feature'],dtype=torch.float32)
          require(t_sha(u)==z['feature_sha']and t_sha(v)==r['feature_sha'],'actual source TRAIN feature bytes')
          a=u@W;b=v@W;require(t_sha(a)==z['scores_sha']and t_sha(b)==r['scores_sha'],'actual source TRAIN score bytes')
          win=int(b.argmax());current=int(a.argmax())
          def rivals(scores):
            t=scores.clone();t[win]=-torch.inf;ri=int(t.argmax());gap=float(scores[win]-t[ri])
            content=t.clone();content[eos_col]=-torch.inf;ci=int(content.argmax())if bool(torch.isfinite(content).any())else None
            return dict(rival=ri,gap=gap,rival_is_eos=ri==eos_col,content_rival=ci,content_gap=None if ci is None else float(scores[win]-content[ci]),eos_gap=None if win==eos_col else float(scores[win]-scores[eos_col]))
          rr=rivals(b);yy=rivals(a);entries.append(dict(source=sid,status='observed',reference_winner=win,current_winner=current,reference=rr,candidate=yy,exact_winner_retained=current==win,strict_retained=current==win and yy['gap']>0,reference_tie=rr['gap']==0,candidate_tie=yy['gap']==0))
        ok=len(entries)==len(members)and all(z.get('strict_retained',False)for z in entries)
        if ok:feasible.append(dose)
        table.append(dict(dose=dose,strict_all_retained=ok,entries=entries))
      best=min(feasible)if feasible else None;result.append(dict(key=key,members=members,L2_selected=score_choice[key],shadow_lowest_strict_dose=best,disagreement=best!=score_choice[key],candidates=table))
    require(t_sha(W)==pin0,'exact frozen W after label-free shadow')
    return result
def run(core,bridge,ex,arm,save,score_extension=False):
    base=arm['evaluations']['B3'];reference=arm['evaluations']['B1'];root=pin(core);out=dict(status='in_progress',owner=root,train_only=list(A),candidates={},results={},no_held_fit=True);arm['alignment_probe']=out;save()
    groups={s:bridge.declared[s].key+(bridge.declared[s].context.literal,bridge.declared[s].operation)for s in A}
    for dose in range(4):
        m=NativeIdentityMAP(core,bridge,'identity_context');prep=AlignmentPrep(core,bridge,{key:dose for key in groups.values()},'cue')
        with m.scope(),prep.scope():v=ex.evaluate(A,features_for=A)
        require(pin(core)==root,'exact fit read owner restored')
        if dose==0:require(equal(v,{s:base[s]for s in A}),'exact stock actual TRAIN geometry')
        out['candidates'][dose]=dict(evaluations=v,prep=prep.rows);save()
    def f(z):return z['rows'][0]
    table={}
    for dose,v in out['candidates'].items():
        receipt={r['source']:r for r in v['prep']};table[dose]={s:{**f(z),'qualified':receipt[s]['qualified']}for s,z in v['evaluations'].items()}
    choice,detail=select({s:f(reference[s])for s in A},table,groups);out['choice']=detail;save()
    for mode in ('cue','sham'):
        m=NativeIdentityMAP(core,bridge,'identity_context');prep=AlignmentPrep(core,bridge,choice,mode)
        with m.scope(),prep.scope():v=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
        require(pin(core)==root,'exact full actual selected prep owner restored')
        out['results'][mode]=dict(evaluations=v,prep=prep.rows,actual_ticks=sum(z['ticks']for z in v.values()),old_correct=sum(v[s]['correct']for s in A+AH),new_correct=sum(v[s]['correct']for s in B+BH));save()
    require([(r['source'],r['dose'])for r in out['results']['cue']['prep']]==[(r['source'],r['dose'])for r in out['results']['sham']['prep']],'matched actual selected prep ticks')
    if 'negative'in arm:
        neg=tuple(arm['negative']);old=ex.teacher
        try:
            ex.teacher={**old,**{s:{'response':'unknown'}for s in neg}}
            m=NativeIdentityMAP(core,bridge,'identity_context');prep=AlignmentPrep(core,bridge,choice,'cue')
            with m.scope(),prep.scope():v=ex.evaluate(neg,max_tokens=3)
            require(equal(v,arm['negative'])and all(r['dose']==0 and not r['qualified']for r in prep.rows)and pin(core)==root,'exact original unknown source read no adaptive preparation')
            out['negative']=dict(evaluations=v,prep=prep.rows,original_exact=True)
        finally:ex.teacher=old
    if score_extension:
        W=core.spiking_language_loop.w_projector;wsha=t_sha(W);cross=arm['observed_score_crossover'];require(cross['B1_W_pins']==cross['B3_W_pins']=={'all':wsha},'exact original same frozen W')
        s_choice,s_detail=select_score({s:f(reference[s])for s in A},table,groups,W)
        shadow=winner_gap_shadow({s:f(reference[s])for s in A},table,groups,W,s_choice)
        extra=dict(status='in_progress',choice=s_detail,projector_sha=wsha,results={},identical_choice=s_choice==choice,winner_gap_shadow=shadow,shadow_no_selection=True);out['score_space']=extra;save()
        if s_choice==choice:
            extra['results']=out['results'];extra['negative']=out.get('negative');extra['reused_exact_matching_observation']=True
        else:
            for mode in ('cue','sham'):
                m=NativeIdentityMAP(core,bridge,'identity_context');prep=AlignmentPrep(core,bridge,s_choice,mode)
                with m.scope(),prep.scope():v=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
                require(pin(core)==root and t_sha(W)==wsha,'exact actual score alignment owner restored')
                extra['results'][mode]=dict(evaluations=v,prep=prep.rows,actual_ticks=sum(z['ticks']for z in v.values()),old_correct=sum(v[s]['correct']for s in A+AH),new_correct=sum(v[s]['correct']for s in B+BH));save()
            require([(r['source'],r['dose'])for r in extra['results']['cue']['prep']]==[(r['source'],r['dose'])for r in extra['results']['sham']['prep']],'matched score-space source/sham dose')
            if 'negative'in arm:
                neg=tuple(arm['negative']);old=ex.teacher
                try:
                    ex.teacher={**old,**{s:{'response':'unknown'}for s in neg}}
                    m=NativeIdentityMAP(core,bridge,'identity_context');prep=AlignmentPrep(core,bridge,s_choice,'cue')
                    with m.scope(),prep.scope():v=ex.evaluate(neg,max_tokens=3)
                    require(equal(v,arm['negative'])and all(r['dose']==0 and not r['qualified']for r in prep.rows)and pin(core)==root,'exact score-space unknown source')
                    extra['negative']=dict(evaluations=v,prep=prep.rows,original_exact=True)
                finally:ex.teacher=old
        require(pin(core)==root and t_sha(W)==wsha,'exact final score-space native owner W')
        extra.update(status='complete',root_restored=True);save()
    out.update(status='complete',root_restored=True,baseline_old=sum(base[s]['correct']for s in A+AH),baseline_new=sum(base[s]['correct']for s in B+BH));save()
    return out
