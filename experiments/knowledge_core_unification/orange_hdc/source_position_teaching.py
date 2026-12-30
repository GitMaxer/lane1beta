"""Matched physical teacher context on prior actually observed position evidence."""
from native_flat_scope import require,pin
from native_source_dht_return import SourceDHTReturn
from native_position_vote_scope import PositionVoteScope
from bridge_checkpoint import BridgeCheckpoint
from local_margin_credit import CreditPolicy
def metrics(values,train,held,extra_train,extra_held):
    return {k:sum(values[s]['correct']for s in v)for k,v in [('selected_train',train),('selected_held',held),('untouched_train',extra_train),('untouched_held',extra_held)]}
def train_gate(shadow,train):
    gate={}
    for sid in train:
        found=False
        for z in shadow['position_trace']:
            if z['source']!=sid or z['prefix']or z['status']!='qualified_shadow'or not z['projected_votes']:continue
            ids={i for rows in z.get('projected_ancestry',{}).values()for i in rows}
            found=found or any(r['source']==sid and r['physical_tick']==z['physical_tick']and r['cue_norm']>0 and ids&set(r['provenance'].get('mesh_source_episode_ids',()))for r in shadow['actual_mesh_recall_trace'])
        gate[sid]=found
    return gate
def run(core,bridge,ex,witnesses,report,save,compact_shadow=None):
    panel=tuple(report['panel']);train=panel[:4];held=panel[4:];alltrain=report['train'];allheld=report['held']
    extra_train=tuple(alltrain[i]for i in(4,6,16,18));extra_held=tuple(allheld[i]for i in(2,4,8,10));extra=extra_train+extra_held
    require(len(set(panel+extra))==len(panel+extra),'fixed independent untouched source cohorts')
    original=report['arms'];shadow=original['cue_token_position_shadow'];gate=train_gate(shadow,train)
    out=dict(status='not_admitted',train_only_gate=gate,extra_train=extra_train,extra_held=extra_held,no_held_fit=True)
    if sum(gate.values())<2:return out
    cp=BridgeCheckpoint(core,bridge);root=cp.restore();out.update(status='in_progress',baseline={},arms={},root=root)
    report['post_position_teaching']=out;save()
    def evaluate(ids,enabled,omission=None):
        a=SourceDHTReturn(core,bridge,witnesses,'bound',True,True);p=PositionVoteScope(a,enabled);rows=None
        if omission is None:
            with a.scope(),p.scope():v=ex.evaluate(ids,features_for=ids,max_tokens=3)
        else:
            from native_memory_omission import QualifiedMemoryOmission
            o=QualifiedMemoryOmission(p,omission)
            with a.scope(),p.scope(),o.scope():v=ex.evaluate(ids,features_for=ids,max_tokens=3)
            rows=o.rows
        result=dict(evaluations=v,position_trace=p.rows,retrieval=a.rows,votes=a.vote_rows,mesh=a.mesh_rows,preconditions=a.preconditions)
        if rows is not None:result['omission_trace']=rows
        return result
    try:
        for name,enabled in(('horizon',False),('position',True)):
            r=evaluate(extra,enabled);r['evaluations']={**original['cue_token_position'if enabled else 'cue_token_position_shadow']['evaluations'],**r['evaluations']}
            r['metrics']=metrics(r['evaluations'],train,held,extra_train,extra_held);out['baseline'][name]=r;require(cp.restore()==root,'untouched baseline exact physical/source checkpoint');save()
        for name,enabled in(('horizon',False),('position',True)):
            require(cp.restore()==root,'exact independently restored matched teacher root')
            a=SourceDHTReturn(core,bridge,witnesses,'bound',True,True);p=PositionVoteScope(a,enabled);credit=CreditPolicy('waterfill',cap=256);lessons=[]
            with a.scope(),p.scope():
                for j,s in enumerate(train):
                    lessons.append(ex.teach(s,2000+j,credit))
            teacher_trace=dict(preconditions=a.preconditions,retrieval=a.rows,votes=a.vote_rows,mesh=a.mesh_rows,position_trace=p.rows)
            trained=pin(core);results={}
            for mode,e in(('horizon',False),('position',True)):
                z=evaluate(panel+extra,e);z['metrics']=metrics(z['evaluations'],train,held,extra_train,extra_held);results[mode]=z
                require(pin(core)==trained,'exact post teacher physical read restore')
            neg=tuple(q.source_id for q in bridge.declared.values()if q.split=='negative'and q.operation=='partner')[:2];old=ex.teacher
            try:
                ex.teacher={**old,**{s:{'response':'unknown'}for s in neg}};negative=evaluate(neg,True)
                require(all(z['status']!='qualified_position_return'for z in negative['position_trace']),'negative no temporal position authority')
            finally:ex.teacher=old
            require(pin(core)==trained,'exact post negative physical owner')
            compact=None
            if compact_shadow is not None:
                try:compact=compact_shadow.audit(results['position']['evaluations'])
                except (ValueError,RuntimeError,TypeError,AttributeError,KeyError)as e:compact=dict(status='refused',reason=str(e),no_native_return=True)
                require(pin(core)==trained,'passive native compact trained score shadow leaves owner exact')
            if enabled:
                def selected(m):return m['selected_train']+m['selected_held']
                post=selected(results['position']['metrics']);pre=selected(out['baseline']['position']['metrics']);control=selected(out['arms']['horizon']['results']['position']['metrics'])
                out['omission_diagnostic']=dict(status='not_admitted',strict_selected_post=post,strict_selected_pre=pre,strict_selected_control=control,held_panel=held+extra_held)
                if post>pre or post>control:
                    diag=out['omission_diagnostic'];diag.update(status='in_progress',post={})
                    for mode in ('direct','all_votes'):
                        diag['post'][mode]=evaluate(held+extra_held,True,mode)
                        require(pin(core)==trained,'fixed post teacher owner after qualified omission');save()
            require(cp.restore()==root,'exact teacher owner/sidecar restore')
            out['arms'][name]=dict(lessons=lessons,teacher_trace=teacher_trace,trained_root=trained,results=results,negative=negative,root_restored=True)
            if compact is not None:out['arms'][name]['transition_shadow']=compact
            save()
        if out.get('omission_diagnostic',{}).get('status')=='in_progress':
            diag=out['omission_diagnostic'];diag['pre']={}
            for mode in ('direct','all_votes'):
                diag['pre'][mode]=evaluate(held+extra_held,True,mode)
                require(cp.restore()==root,'exact pre teacher owner after qualified omission');save()
            diag['status']='complete';diag['root_restored']=True
        out['ticks_matched']=[z['ticks']for z in out['arms']['horizon']['lessons']]==[z['ticks']for z in out['arms']['position']['lessons']]
        out.update(status='complete',root_restored=True)
    finally:require(cp.restore()==root,'exact final original teacher fork root')
    return out
