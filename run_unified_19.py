"""Actual host: disjoint validation, fixed decoder FF-share ablation, live NREM capture.
Synthetic recognition, not next-token prediction. Native replay disabled.
"""
from run_consolidation_14 import *
import hashlib
from ziwago.scco.local_credit import LocalCredit
from ziwago.scco.unified_credit import (
    FunctionalEvaluation, UnifiedCredit, ablate_share, physical_binding,
)
from ziwago.core.local_credit_hooks import ACTIVE


def native_losses(c,rows,credit,episode):
    snap=c.export_runtime_state()
    try:
        c.learning_enabled=False;c.life.training_active=False
        if episode=='all_fast':
            for syn in credit.synapses:syn.w_fast.zero_()
        elif episode=='all_claims':
            for (z,r,p),shares in credit.ledger.claims.items():
                syn=credit.synapses[z];f=float(syn.w_fast[r,p]);v=sum(shares.values())
                assert f==credit.ledger.expected[(z,r,p)] and f*v>0 and abs(v)<=abs(f)+1e-12
                syn.w_fast[r,p]=f-v
        elif episode is not None:ablate_share(credit,episode)
        loss=[];mesh_events=[]
        for k,cue in rows:
            out=c.life.present(c,cue,plastic_override=False)
            logits=c.spiking_language_loop.predict(out,IDS)
            if c.chemistry.phase!='awake':raise RuntimeError('validation not awake')
            event=bool(c.spiking_language_loop.last_spike_nonzero)
            mesh_events.append(event)
            loss.append(float(-logits.double().log_softmax(0)[k]) if event else None)
        return FunctionalEvaluation(tuple(loss),tuple(mesh_events))
    finally:
        c.load_runtime_state(snap,remove_missing_attributes=True)
        assert differences(snap,c.export_runtime_state())==[]
        assert all(s is col.w_ff for s,col in zip(credit.synapses,c.moe_cortex.columns))


def native_operator_binding(c):
    """Fingerprint learned operators that define this harness's FEC score.

    Dynamic membrane and chemistry state is restored around every validation
    call and is intentionally not treated as a parameter-generation change.
    """
    h=hashlib.sha256()
    def add(name,value):
        h.update(name.encode('utf-8'));h.update(b'\0')
        if isinstance(value,torch.Tensor):
            tensor=value.detach().cpu().contiguous()
            h.update(repr((str(tensor.dtype),tuple(tensor.shape))).encode('ascii'))
            h.update(tensor.view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(value).encode('utf-8'))
        h.update(b'\0')

    loop=c.spiking_language_loop
    for name in ('architecture_id','token_ids','token_to_col','mesh_vector_dim',
                 'pattern_feature_dim','rate_feature_dim'):
        add('sll.'+name,getattr(loop,name))
    for name in ('mesh_vector_encoder','temporal_encoder','w_projector'):
        add('sll.'+name,getattr(loop,name))

    cortex=c.moe_cortex
    for name in ('w_router','homeostatic_expert_theta'):
        add('cortex.'+name,getattr(cortex,name))
    mesh=cortex.synaptic_mesh
    for name in ('zone_targets','zone_connection_weights','recurrent_targets',
                 'recurrent_connection_weights'):
        value=getattr(mesh,name,None)
        if isinstance(value,torch.Tensor):add('mesh.'+name,value)
    for key,connector in sorted(cortex.inter_column_32x32.items()):
        add(f'inter_column.{key}.col_indices',connector.col_indices)
        add(f'inter_column.{key}.block_weights',connector.block_weights)
    for name in ('w_k','w_v','w_r'):
        value=getattr(cortex.bio_rwkv,name,None)
        if isinstance(value,torch.Tensor):add('bio_rwkv.'+name,value)
    for cid,column in enumerate(cortex.columns):
        for name in ('w_pv','w_pv_in','w_sst_in','w_vip_in',
                     'ff_layer_gain','fb_layer_gain'):
            value=getattr(column,name,None)
            if isinstance(value,torch.Tensor):add(f'column.{cid}.{name}',value)
        for syn_name in ('w_ff','w_fb','w_rec'):
            syn=getattr(column,syn_name)
            for name in ('w_fast','w_slow','mask','pinned_block_mask'):
                value=getattr(syn,name,None)
                if isinstance(value,torch.Tensor):add(f'column.{cid}.{syn_name}.{name}',value)
        dendrite=getattr(column,'dendrite',None)
        for name in ('mask','w_syn','alpha','w_branch_cascade','w_apical_gate'):
            value=getattr(dendrite,name,None)
            if isinstance(value,torch.Tensor):add(f'column.{cid}.dendrite.{name}',value)
    return h.hexdigest()


def run(seed,modes=('rest','functional'),diagnostics=False):
    torch.set_num_threads(1);c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.life.cfg.ticks_per_token=12;c.scco_metabolic_mode='calcium';c.life.cfg.criticality_control_enabled=False
    c.spiking_language_loop.ensure_tokens(IDS)
    syn=[col.w_ff for col in c.moe_cortex.columns]
    local=LocalCredit(syn,[0]*3,capacity=24,max_claims=4096,per_episode=256,ttl=8192)
    u=UnifiedCredit(local,3,operator_binding=lambda:native_operator_binding(c),
                    min_gain=.002,min_wins=3,max_candidates=4,virtual_budget=720,factor=.5)
    train,held=dataset(seed);valid=held[:12];test=held[12:];train=train[:48]
    outcomes=[]
    for e,(k,cue) in enumerate(train):
        token=u.begin(e,int(c.chemistry.tick))
        try:
            out=c.life.present(c,cue,plastic_override=True);assert c.chemistry.phase=='awake'
            scores=c.spiking_language_loop.predict(out,IDS);u.predict(token,int(c.chemistry.tick),scores)
            stat=c.spiking_language_loop.learn(out,k,IDS)
            cues=[torch.zeros(s.n_pre) for s in syn]
            for z in out.active_expert_ids:cues[z]=c.moe_cortex.columns[z]._last_x_ff.detach().clone().flatten()
            receipt,obs=u.confirm(token,int(c.chemistry.tick),k,cues);outcomes.append(receipt)
        except BaseException:
            if u.pending is not None:u.abort(token,int(c.chemistry.tick))
            raise
    assert ACTIVE.get() is None
    tick=int(c.chemistry.tick);snap=c.export_runtime_state();before=weights(c)
    assessment=u.review(tick,len(valid),12,lambda e:native_losses(c,valid,local,e))
    assert differences(snap,c.export_runtime_state())==[]
    print(seed,'assessment',assessment,flush=True)
    diagnostic=None
    if diagnostics:
        diagnostic={}
        for e in (None,'all_claims','all_fast'):
            measured=native_losses(c,valid,local,e)
            eventful=[float(x) for x,available in zip(measured.losses,measured.mesh_events)
                      if available]
            diagnostic[str(e)]={
                'eventful_nll':float(np.mean(eventful)) if eventful else None,
                'eventful_rows':len(eventful),
                'validation_rows':len(measured.losses),
            }
        diagnostic['virtual_ticks']=3*len(valid)*12
        diagnostic['fast_mass']=sum(float(s.w_fast.abs().sum()) for s in syn)
        diagnostic['tracked_mass']=local.ledger.mass()
        print(seed,'group diagnostics',diagnostic,flush=True)
    pre=evaluate(c,test);c.life.replay.clear();c.life.training_active=False
    sleep_snap=c.export_runtime_state();branch_results={}
    for mode in modes:
        c.load_runtime_state(sleep_snap,remove_missing_attributes=True);c.chemistry.request_sleep();load=[];events=[];max_release=0.;eligible=0
        mass_binding=physical_binding(local);mass_episode=assessment['candidates'][0]['episode'] if assessment['candidates'] else None
        for i in range(5000):
            c.life.tick(c,torch.zeros(64));ch=c.chemistry
            release=float((ch.zone_atp/(1+(ch.zone_ado/.35)**2)).min());eff=ch.zone_load+ch.physiology_cfg.calcium_load_gain*ch.last_inputs['calcium_load_signal'];mx=float(eff.max());load.append(float(eff.mean()))
            if ch.phase=='nrem':max_release=max(max_release,release);eligible+=int(release>=.65 and mx<=.35)
            if mode=='functional':
                event=u.sleep_tick(int(ch.tick),ch.phase,release,mx)
                if event is not None:events.append(event)
            if mode=='mass_control' and not events and mass_episode is not None and ch.phase=='nrem' and release>=.65 and mx<=.35:
                if physical_binding(local)!=mass_binding:raise RuntimeError('mass control binding changed')
                r=local.capture(local.last_capture+1,mass_episode,int(ch.tick),local.epochs,u.cues[mass_episode],u.factor)
                events.append(dict(status='mass_control_not_functionally_qualified',episode=mass_episode,tick=int(ch.tick),**r))
            if ch.phase=='awake':break
        post=weights(c);result=dict(rest_ticks=i+1,phase=ch.phase,physiology=state(c),mean_load=float(np.mean(load)),max_nrem_min_release=max_release,eligible_ticks=eligible,events=events,slow_l1_change=sum(float((a-d).abs().sum()) for (a,b,t),(d,e,z) in zip(post,before)),fast_l1_change=sum(float((b-e).abs().sum()) for (a,b,t),(d,e,z) in zip(post,before)),test=evaluate(c,test) if ch.phase=='awake' else None)
        branch_results[mode]=result;print(seed,mode,result,flush=True)
    return dict(seed=seed,train_n=len(train),train_correct=sum(r.reward>0 for r in outcomes),train_mean_nll=float(np.mean([r.loss for r in outcomes])),validation_n=len(valid),test_n=len(test),pretest=pre,review=assessment,group_diagnostic=diagnostic,branches=branch_results,ledger=local.ledger.report(),proposal_remaining=u.proposal is not None)
def mass_run(seed):return run(seed,('mass_control',))
def diagnostic_run(seed):return run(seed,(),diagnostics=True)

if __name__=='__main__':
    mass_only='--mass-only' in sys.argv;diag_only='--diagnostic-only' in sys.argv
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(diagnostic_run if diag_only else mass_run if mass_only else run,[3407,3511]))
    (ROOT/'results'/('group_19.json' if diag_only else 'mass_control_19.json' if mass_only else 'unified_19.json')).write_text(json.dumps(dict(runs=r,note='Synthetic recognition. Validation first 12 held-out rows, final test remaining 24. Virtual full-state restore checked. Native replay disabled, no ordinary learning during sleep. FEC is single fixed-head FF share ablation; not SEM credit. Resource accounting excludes wall time and physical ATP costs of virtual work.'),indent=2,allow_nan=False))
