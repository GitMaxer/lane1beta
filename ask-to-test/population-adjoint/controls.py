"""Independent arithmetic stress controls (not physiological or learning proof)."""
import json,sys,types
import torch
import numpy as np
from types import SimpleNamespace
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language import scalable_events as se
from ziwago.cognition.language.role_product import fit_product
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
from population_adjoint import oracle,assembled,adjusted_credit,compare,guarded_predict

torch.set_num_threads(1)
def emit(row):print(json.dumps(row,allow_nan=False),flush=True)
def fixture(seed,code,ticks=3):
    g=torch.Generator().manual_seed(seed)
    loop=CoincidenceLanguageLoop(SimpleNamespace(n_columns=2,neurons_per_column=128,n_in=64),seed=seed)
    if code=='role-product':
        loop.select_onset_code(code);loop.role_basis=fit_product(torch.randn(12,2,64,generator=g))
    ff=[]
    for t in range(ticks):
        a=torch.rand(1,128,generator=g)+.1;src=torch.full((1,128),-1,dtype=torch.long);src[0,:48]=0;src[0,48:96]=1;src[0,96:112]=-2
        spikes=torch.zeros(2,1,128);spikes[0,0,:8]=1;spikes[1,0,64:72]=1
        ff.append(SimpleNamespace(tick_id=t+1,mesh_activity=a,mesh_final_source=src,zone_afferents=torch.randn(2,1,64,generator=g),spikes_by_zone=spikes))
    return loop,ff,g

for seed in (71,83):
 for case in ('ordinary_onset','ordinary_history','silent_prefix_history','eventless_all','role_onset','role_history','below_pop_epsilon','above_pop_epsilon','zero_afferent'):
    role=case.startswith('role');onset=case.endswith('onset');loop,frames,g=fixture(seed,'role-product' if role else 'ordinary',ticks=3)
    previous=torch.randn(64,generator=g);previous=previous/previous.norm()
    if case=='silent_prefix_history':frames[0].mesh_final_source.fill_(-2);frames[0].spikes_by_zone.zero_()
    if case=='eventless_all':
        for f in frames:f.mesh_final_source.fill_(-2);f.spikes_by_zone.zero_()
    if case=='zero_afferent':
        for f in frames:f.zone_afferents.zero_()
    out=SimpleNamespace(zone_event_frames=frames,language_onset=onset)
    if case.endswith('pop_epsilon'):
        loop.last_features[64:128].copy_(previous);loop.predict(out,[])
        raw=loop.last_mesh_vector_bins.mean(0)@loop.temporal_encoder
        target=0.8e-6 if case=='below_pop_epsilon' else 1.2e-6
        loop.temporal_encoder.mul_(target/float(raw.norm()))
    loop.last_features[64:128].copy_(previous);loop.predict(out,[])
    credit=torch.randn(loop.d_features,generator=g)*.03
    f,gs,m=oracle(loop,frames,previous,onset,credit)
    row={'stage':'arithmetic_control','case':case,'seed':seed,'onset':onset,'meta':m,'feature_error':float((f-loop.last_features.double()).abs().max()),'native_eventful':loop.last_spike_nonzero}
    if not loop.last_spike_nonzero:
        row['native_abstention']='eventless forward; native learn refuses';row['oracle_grad_max']=max(float(x.abs().max()) for x in gs)
    elif min(m['u_norm'],m['history_norm'],m['binding_norm'])<=1e-12:
        row['native_abstention']='no direction / normalization below 1e-12; source _unit_vjp returns zero rather than F.normalize linear derivative';row['oracle_grad_max']=max(float(x.abs().max()) for x in gs)
    else:
        stock=assembled(loop,frames,se.local_credit(loop,frames,previous,onset,credit));fixed=assembled(loop,frames,se.local_credit(loop,frames,previous,onset,adjusted_credit(loop,onset,credit)))
        row.update(stock=compare(stock,gs,seed),corrected=compare(fixed,gs,seed))
    emit(row)
# Actual pre-receipt predict guard on validated packet, with ordinary role-aligned
# trace and unsupported aligned-product architecture. Refusal must not mutate
# pending credit state, scored flags, last feature state, or input frames.
for mode in ('external_role_trace','aligned_product'):
    loop,frames,g=fixture(71,'ordinary');out=SimpleNamespace(zone_event_frames=frames,language_onset=True)
    if mode=='aligned_product':loop.select_onset_code('aligned-product')
    else:loop._active_role_aligned_trace=torch.ones(8,256)
    loop.ensure_tokens([1,2,3]);loop.learning_enabled=True
    original=type(loop).predict;prev=data_sha256(loop.last_features);pkt=data_sha256([(f.mesh_activity,f.mesh_final_source,f.zone_afferents,f.spikes_by_zone) for f in frames]);assert loop not in _PREDICTIONS
    try:guarded_predict(original,loop,out,loop.token_ids)
    except ValueError as exc:
        assert loop not in _PREDICTIONS and not getattr(out,'_scored_for_credit',False) and data_sha256(loop.last_features)==prev and data_sha256([(f.mesh_activity,f.mesh_final_source,f.zone_afferents,f.spikes_by_zone) for f in frames])==pkt
        emit({'stage':'aligned_guard','mode':mode,'refused_before_pending_receipt':True,'exact_features_and_input':True,'reason':str(exc)})
    else:raise AssertionError('unsupported credit accepted')
emit({'stage':'summary','status':'completed'})
