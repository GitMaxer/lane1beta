"""N10 prospective complete public native generation at fixed checkpoints.

Both fixed existing modes and caps are measured, never selected by HELD.
Actual public generator, official independent rollout verifier, registered
vocabulary, no release/readout/threshold/state overrides, no GOA/HKB.
"""
from pathlib import Path
import json,tempfile
import torch
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_native_discriminative import study as n6
from experiments.knowledge_core_unification.goa_orange_native_ca3 import diagnostic as n7
from experiments.knowledge_core_unification.goa_orange_native_consistent import study as n8
from experiments.knowledge_core_unification.goa_orange_native_event_loss import study as n9
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,scoped_native_readout
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.evaluation.native_generation_probe import GenerationCase,_observe_raw_eos,_validate_observed_rollout,score_raw_generation

SOURCE='345a09b17f950e031c38759ac679c024fdc0291d'
N9_SOURCE='f34d66cba82268d0c6e36d328726130c2fdec861'
SEEDS=(13611,13613,13617)
MODES=('native','consistent')
CAPS=(0,2)
CHECKPOINTS=(0,5,6,7,10)
MAX_TOKENS=3


def compact_ticks(mesh,soma,branches):
    """Retain real full source masks, tick seals, no duplicate raw conductance archive."""
    by={r['tick']:[]for r in mesh};bb={r['tick']:[]for r in mesh}
    for r in soma:by[r['tick']].append(r)
    for r in branches:bb[r['tick']].append(r)
    result=[]
    for m in mesh:
        t=m['tick'];result.append(dict(tick=t,seal=n4.seal([m,by[t],bb[t]]),spikes=m['spikes'],proposal=m['proposal'],final=m['final'],zone_weights=m['zone_weights'],activity_sha=n4.seal(m['activity']),chemistry=m['chemistry'],local_gain=m['local_gain'],branch_active=sum(x['branch_act']['nonzero']for x in bb[t]),actual_soma_count=len(by[t])))
    return result


def read_public(owner,key,mapping,mode,cap):
    before=capture_native_checkpoint(owner);rng=n4.n2._pin_rng();weight=n4.fixture.weight_sha(owner);bank=n7.bank_state(owner.dendritic_plateau_readout);trace=Trace.empty();prompt=n4.baseline.prompt(key)
    with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
        with owner.evaluation_context(strict_content=True):
            with n9.observed_pipeline(owner)as(soma,branches,mesh,features),n4.observed_distribution(owner)as scores,n6.observed_features(owner)as qfeatures:
                with _observe_raw_eos(owner,strict=True,recovery_cap=cap)as receipts:
                    result=owner.pure_neural_generate_response(prompt,max_tokens=MAX_TOKENS,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=cap,query_preparation_mode=mode,release_adaptation=False)
                end_tick=int(owner.chemistry.tick);ticks=end_tick-before.tick
                # The answer enters only the detached evaluator after completion.
                expected=n4.baseline.target(key,mapping);case=GenerationCase(prompt,'held'if key in n6.HELD else 'seen',prompt,(owner.decode_tokens([expected]).strip(),))
                verified=_validate_observed_rollout(owner,case,result,receipts,start_tick=before.tick,end_tick=end_tick,max_tokens=MAX_TOKENS,recovery_cap=cap,release_adaptation=False)
                scored=score_raw_generation(case,result,eos_token_id=owner.eos_token_id,physical_ticks=ticks,max_tokens=MAX_TOKENS,expected_vocab_count=len(owner.spiking_language_loop.token_ids));scored.update(verified)
                assert result['query_preparation_mode']==mode and result['generation_route']=='beam_decoder'and result['online_dopamine_imprinted_tokens']==0
                r=dict(prompt=prompt,held=key in n6.HELD,mode=mode,cap=cap,tokens=result['selected_surface_token_ids'],finish=result['generation_finish_reason'],decisions=result['selected_decoder_decision_token_ids'],output=result['pure_weight_generated_response'],ticks=ticks,decoder_features=qfeatures,physical=trace.physical,scores=scores,features=features,official_receipts=receipts,official_score=scored,ca3_history=trace.ca3,queries=trace.queries,release=result['cortical_fast_adaptation_release'],recovery=result['mesh_recovery'],tick_seals=compact_ticks(mesh,soma,branches))
    assert capture_native_checkpoint(owner)==before and n4.n2._pin_rng()==rng and n4.fixture.weight_sha(owner)==weight and n7.bank_state(owner.dendritic_plateau_readout)==bank
    n4.baseline._check_trace(trace);r['validation']=n9.validate_pipeline(soma,branches,mesh,features)
    assert len(mesh)==ticks and [m['tick']for m in mesh]==list(range(before.tick+1,before.tick+1+ticks))
    assert len(scores)==len(features)==len(receipts)==len(qfeatures)
    assert all(s['event']==f['event']==o['eventful']for s,f,o in zip(scores,features,receipts,strict=True))
    r['qualification']=n4.evaluate(r,expected)
    # Strict own rubric additionally requires positive margin and actual
    # source spikes+final tags at both earned positions, not just text.
    if r['qualification']['qualified']:assert scored['completed_correct']and verified['native_surface_verified']
    return r


def stage_read(owner,keys,mapping,mode):
    frozen=capture_native_checkpoint(owner);rows=[]
    for key in keys:
        for cap in CAPS:
            r=read_public(owner,key,mapping,mode,cap);rows.append(r)
    assert capture_native_checkpoint(owner)==frozen
    return dict(rows=rows,bank=n7.bank_state(owner.dendritic_plateau_readout),weight=n4.fixture.weight_sha(owner)),sum(r['ticks']for r in rows)


def results_gate(stages,cap):
    a=[r for r in stages['6']['rows']if r['cap']==cap];b=[r for r in stages['10']['rows']if r['cap']==cap]
    fixed=n6.stock_gate(a,b);history={}
    for k in ('5','6','7'):
        old=[r for r in stages[k]['rows']if r['cap']==cap and r['qualification']['qualified']];known={r['prompt']:r for r in old};terminal={r['prompt']:r for r in b};classes=sorted({r['qualification']['expected']for r in old})
        history[k]=dict(positive=sorted(known),distinct_targets=classes,retained_terminal=sorted(p for p,r in known.items()if p in terminal and terminal[p]['qualification']['qualified']and (r['tokens'],r['finish'])==(terminal[p]['tokens'],terminal[p]['finish'])))
    fixed['fixed_checkpoint_retention']=history
    # No selecting stage5 or7 in place of fixed A6 gate.
    return fixed


def run_owner(seed,mode,root):
    owner=n4.setup(seed,root);mapping=n4.mapping_for(seed);ticks=0;training=[];stages={}
    try:
        initial=capture_native_checkpoint(owner);weight=n4.fixture.weight_sha(owner);stages['0'],t=stage_read(owner,n6.A_KEYS,mapping,mode);ticks+=t
        for wave,stage,key in n6.schedule(seed):
            x=n8.train(owner,key,mapping,wave,stage,mode);ticks+=x['ticks'];training.append(x)
            if wave in CHECKPOINTS:
                keys=n6.A_KEYS if wave<=6 else n6.ALL_KEYS
                stages[str(wave)],t=stage_read(owner,keys,mapping,mode);ticks+=t
        return dict(seed=seed,mode=mode,mapping=mapping,initial_parent=initial.state['runtime_sha256'],initial_weight=weight,training=training,stages=stages,gates={str(c):results_gate(stages,c)for c in CAPS},physical_ticks=ticks)
    finally:owner.close()


def run(seed,mode):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:r=run_owner(seed,mode,n4._root(td))
    return dict(source=SOURCE,n9_source=N9_SOURCE,rows=[r],physical_ticks=r['physical_ticks'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args();print(json.dumps(run(a.seed,a.mode),allow_nan=False))
