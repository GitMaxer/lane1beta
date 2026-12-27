"""Wave38 actual receiver anchor with explicit synthetic and real capture controls."""
import copy
from dataclasses import replace
import pytest
import torch

from test_trace_first_trainer import tiny,_corpus
from ziwago.cortex.trace_frozen_replay import FrozenReplayBatch,_payload,_prepare
from ziwago.cognition.language.trace_role_geometry import RoleTraceBatch,apply_native_role_gate
from ziwago.organism.native_replay_capture import NativeReplayCase,capture_native_replay_cases
from ziwago.organism.native_zone_calibration import compile_native_zone_calibration
from ziwago.organism.native_legal_sequence import assemble_native_legal_sequence,_PROTOCOL
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from ziwago.organism.trainer_handoff import data_sha256


def synthetic_capture(core,cases,anchor):
    """Constructed software fixture only, not an actual capture receipt."""
    z,n=anchor['anchor']['topology'];base=anchor['anchor']['physical_tick']
    ids=[];families=[];targets=[];ticks=[];zone_rows=[];case_receipts=[]
    for c in cases:
        answer=tuple(core.encode_text(c.response))+(core.eos_token_id,)
        content=[]
        for i,target in enumerate(answer):
            pid=f'{c.case_id}:{i}';t=base+i+1
            ids.append(pid);families.append(c.family_id);targets.append(target);ticks.append([t])
            sp=torch.zeros(z,n,dtype=torch.bool);sp[0,0]=True
            zone_rows.append({'position_id':pid,'frames':({'tick_id':t,'phase':'awake',
                'exposed':torch.ones(z,dtype=torch.bool),'spikes':sp,'zone_afferents':torch.ones(z,64),
                'router_input':torch.ones(64)},)})
            if i<len(answer)-1:content.append({'gold_token_id':target,'physical_tick_ids':[t],'mesh_event_available':True})
            else:term={'target_token':target,'physical_tick_ids':[t],'decision_available':True}
        case_receipts.append({'case_id':c.case_id,'physical_ticks':len(answer),
            'response_positions':len(answer),'eventful':len(answer),'content':content,'termination':term})
    x=torch.ones(len(ids),516);event=torch.ones(len(ids),dtype=torch.bool)
    role=RoleTraceBatch(torch.ones(len(ids),4,256),event);physical=torch.tensor(ticks)
    batch=FrozenReplayBatch(tuple(ids),tuple(families),x,role,apply_native_role_gate(x,role),
                           physical,torch.ones_like(physical,dtype=torch.bool),torch.ones_like(physical,dtype=torch.bool),
                           torch.tensor(targets))
    receipt={'status':'CAPTURED_NOT_ACCEPTED','anchor':anchor['anchor'],'source_restored':True,
             'capture_protocol':dict(_PROTOCOL),'no_live_learning':True,'assimilation_claimed':False,
             'structural_destination_support_checked':True,'cases_sha256':data_sha256([vars(c) for c in cases]),
             'batch_sha256':data_sha256(_payload(batch)),'case_count':len(cases),'positions':len(ids),
             'eventful_positions':len(ids),'physical_ticks_including_prefill':len(ids),'case_receipts':case_receipts,
             'zone_capture':{'evidence':zone_rows,'sha256':data_sha256(zone_rows),'zone_cells':len(ids)*z*n}}
    return batch,receipt


def test_native_calibration_target_is_actual_not_tolerance_reconstructed(tiny,tmp_path):
    corpus=_corpus();r=corpus.shard('train')[0]
    c=NativeReplayCase(r.key,r.component_id,r.raw.prompt,r.response)
    path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    batch,receipt=synthetic_capture(tiny,[c],anchor)
    observed=batch.captured_post_role.clone();observed[0,0]+=1e-6
    batch=replace(batch,captured_post_role=observed)
    receipt['batch_sha256']=data_sha256(_payload(batch))
    recon,*_=_prepare(batch,tiny.spiking_language_loop,'cpu')
    direct=tiny.spiking_language_loop.decoder_input(observed).to(tiny.spiking_language_loop.w_projector)
    assert not torch.equal(recon,direct)
    before=export_native_bundle(tiny)['export_sha256']
    cal=compile_native_zone_calibration(tiny,batch,[c],receipt,corpus)
    assert torch.equal(cal['traces'][0]['native_read'],direct)
    assert cal['native_read_source']=='captured_post_role_native_decoder_input.v1'
    assert cal['max_abs_reconstructed_input_difference']>0
    assert export_native_bundle(tiny)['export_sha256']==before


def _cases(core):
    a,b='neurons','sensory'
    assert core.encode_text(a)!=core.encode_text(b)
    return (NativeReplayCase('a','scene','Which noun',a,(a,b)),
            NativeReplayCase('b','scene','Which noun',b,(a,b)))


def test_strict_legal_assembly_shared_prefix_identity_and_evidence_mutation(tiny,tmp_path):
    cases=_cases(tiny);path=tmp_path/'anchor.pt';anchor=save_trace_anchor(tiny,path)
    batch,receipt=synthetic_capture(tiny,cases,anchor)
    before=export_native_bundle(tiny)['export_sha256']
    prepared=assemble_native_legal_sequence(tiny,batch,cases,receipt,anchor_path=path,anchor_receipt=anchor)
    assert prepared.receipt['positions_before_dedup']==4 and prepared.receipt['unique_prefixes']==3
    assert not prepared.receipt['native_free_parity_verified'] and not prepared.receipt['release_permitted']
    w=tiny.spiking_language_loop.w_projector.clone().requires_grad_()
    loss=prepared.loss(w,chunk=8);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(w.grad).all()
    # Objective metadata corruption cannot silently change EOS.
    amended=replace(prepared,objective_kwargs=dict(prepared.objective_kwargs,eos_column=0))
    with pytest.raises(ValueError,match='evidence changed'):amended.loss(w)
    # Read corruption cannot silently enter the prepared objective.
    prepared.read[0,0]+=1.
    with pytest.raises(ValueError,match='evidence changed'):prepared.loss(w)
    # Tolerance-identical F0 validation does not make shared prefix bytes equal.
    observed=batch.captured_post_role.clone();observed[2,0]+=1e-6
    altered=replace(batch,captured_post_role=observed)
    conflict=dict(receipt,batch_sha256=data_sha256(_payload(altered)))
    with pytest.raises(ValueError,match='Conflicting independently captured shared-prefix'):
        assemble_native_legal_sequence(tiny,altered,cases,conflict,anchor_path=path,anchor_receipt=anchor)
    # Physical evidence disagreement is detected even with equal features.
    conflict=copy.deepcopy(receipt);rows=conflict['zone_capture']['evidence']
    rows[2]['frames'][0]['router_input'][0]+=1.
    conflict['zone_capture']['sha256']=data_sha256(rows)
    with pytest.raises(ValueError,match='Conflicting independently captured shared-prefix'):
        assemble_native_legal_sequence(tiny,batch,cases,conflict,anchor_path=path,anchor_receipt=anchor)
    # Explicit structural receipt cannot be silently omitted.
    with pytest.raises(ValueError,match='structural protocol'):
        assemble_native_legal_sequence(tiny,batch,cases,dict(receipt,structural_destination_support_checked=False),
                                       anchor_path=path,anchor_receipt=anchor)
    assert export_native_bundle(tiny)['export_sha256']==before


def test_actual_native_alternative_capture_preserves_anchor_and_reports_gate(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    cases=_cases(tiny);path=tmp_path/'real-anchor.pt';anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)['export_sha256']
    batch,receipt=capture_native_replay_cases(tiny,cases,anchor_path=path,anchor_receipt=anchor,
        capture_zones=True,verify_destination_support=True,disposable=True,max_positions=8,max_seconds=60.)
    print("actual native alternative eventful",int(batch.role.eventful.sum()),"/",len(batch.case_ids),
          "physical_ticks",receipt["physical_ticks_including_prefill"])
    if not bool(batch.role.eventful.all()):
        with pytest.raises(ValueError,match='genuine eventful'):
            assemble_native_legal_sequence(tiny,batch,cases,receipt,anchor_path=path,anchor_receipt=anchor)
    else:
        prepared=assemble_native_legal_sequence(tiny,batch,cases,receipt,anchor_path=path,anchor_receipt=anchor)
        assert prepared.receipt['unique_prefixes']==3
        assert torch.isfinite(prepared.loss(tiny.spiking_language_loop.w_projector,chunk=8))
        print("actual native legal assembly",prepared.receipt["unique_prefixes"],"unique prefixes")
    assert export_native_bundle(tiny)['export_sha256']==before
