"""Native warmup ownership: no frozen local receivers and exact no-op exit."""
import ast
import subprocess
from pathlib import Path
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256, _corridor_gate
from ziwago.cortex.column import CorticalColumn
import ziwago.cortex.column as column_module

BASE='dc442fcebc97d23aa29ef7a722ead54165440213'


def configured(training=True):
    core=tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1, dual_hippocampus_enabled=False))
    core.life.training_active=training
    return core


def tick(core):
    return core.life.tick(core,torch.ones(64),route_lock_ids=[0,1])


def sha(c):
    return data_sha256(c.export_runtime_state())


def frozen(c):
    result={}
    for i,col in enumerate(c.moe_cortex.columns):
        for name,value in [('pv',col.w_pv_in),('sst',col.w_sst_in),('alpha',col.dendrite.alpha),('w_syn',col.dendrite.w_syn)]:
            result[f'{i}.{name}']=value.clone()
        for name in ('w_ff','w_fb','w_rec'):
            syn=getattr(col,name)
            result[f'{i}.{name}.fast']=syn.w_fast.clone()
            result[f'{i}.{name}.slow']=syn.w_slow.clone()
    return result


def changes(a,b):
    return {k:float((v-b[k]).abs().max()) for k,v in a.items()}


@pytest.mark.parametrize('existing_marker',[False,True])
@pytest.mark.parametrize('exception',[False,True])
def test_noop_native_warmup_restores_exact_state(existing_marker,exception):
    c=configured()
    if existing_marker: c._knowledge_pack_warmup_active=False
    before=sha(c)
    if exception:
        with pytest.raises(RuntimeError,match='deliberate'):
            with c.freeze_internal_warmup() as r:
                raise RuntimeError('deliberate')
    else:
        with c.freeze_internal_warmup() as r: pass
    assert r['closed'] and not r['started']
    assert hasattr(c,'_knowledge_pack_warmup_active') is existing_marker
    assert sha(c)==before


def test_trained_native_warmup_freezes_local_receivers_and_keeps_real_chemistry():
    c=configured()
    for _ in range(3): tick(c)
    before=frozen(c)
    with c.freeze_internal_warmup() as receipt:
        frames=[]
        for _ in range(6):
            out=tick(c)
            frames.append(out.zone_event_frames[0])
            assert c.life.last_tick['zone_learning_enabled']==[True,True]
        # SLL-owned credit may still access the admitted trace; local forward
        # learning suppression does not falsify chemical availability.
        assert c.moe_cortex.columns[0]._mod_ctx['learning_enabled'] is True
    assert [f.tick_id for f in frames]==list(range(4,10))
    assert c.chemistry.tick==9
    assert 'dendrite.w_apical_gate' in receipt['allowed_learning_receivers']
    assert all(v==0 for v in changes(before,frozen(c)).values()),changes(before,frozen(c))
    # Normal learning after leaving the mode is still live.
    tick(c)
    assert any(v>0 for v in changes(before,frozen(c)).values())


@pytest.mark.parametrize('training',[False,True])
def test_ordinary_native_ticks_exact_baseline_parity(training):
    c=configured(training)
    source=subprocess.check_output(['git','show',f'{BASE}:ziwago/cortex/column.py'],cwd=Path(__file__).resolve().parents[1],text=True)
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CorticalColumn')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    g=dict(vars(column_module)); exec(compile(ast.Module(body=[fn],type_ignores=[]),'<baseline-column>','exec'),g)
    baseline=g['step']; candidate=CorticalColumn.step
    anchor=c.export_runtime_state(); sequences=[]
    try:
        for fn in (baseline,candidate):
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            CorticalColumn.step=fn
            seq=[]
            for i in range(6):
                out=tick(c); f=out.zone_event_frames[0]
                seq.append((sha(c),data_sha256(f.spikes_by_zone),data_sha256(f.mesh_activity)))
            sequences.append(seq)
    finally: CorticalColumn.step=candidate
    assert sequences[0]==sequences[1]


def test_actual_all_zone_corridor_and_chemistry_only_probe_are_observational():
    c=configured(); before=sha(c); weights=frozen(c); rows=[]
    with c.evaluation_context():
        for _ in range(4):
            out=tick(c); f=out.zone_event_frames[0]
            rows.append({'tick':f.tick_id,'zones':[{'zone':i,'active':i in f.active_zone_ids,'rate':float(f.spikes_by_zone[i].float().mean())} for i in range(2)],'feature_norms':{'mesh':float(f.mesh_activity.norm())}})
        assert c.chemistry.tick==4
        assert all(v==0 for v in changes(weights,frozen(c)).values())
    assert sha(c)==before
    plan={'zone_corridors':[{'zone':i,'min':0.,'max':1.} for i in range(2)],'feature_norm_corridors':{'mesh':{'min':0.,'max':100.}},'min_active_ticks_per_zone':4}
    result=_corridor_gate(rows,plan)
    assert result['pass'] and result['active_samples_by_zone']==[4,4]
    # Source-preserving real measurement; impossible stricter interval exposes
    # actual positive or absent activity, not manufactured report data.
    plan['zone_corridors'][0].update(min=1.,max=1.)
    assert not _corridor_gate(rows,plan)['pass']


def test_exact_native_chemistry_gain_only_noop_stage_does_not_infer_assimilation():
    """Physical corridor is necessary, not sufficient, for useful output."""
    import time
    from ziwago.organism.trainer_handoff import export_module,make_candidate,run_staged_trial,PLAN_FORMAT
    c=configured(); before=sha(c)
    plan={'format':PLAN_FORMAT,'dataset_sha256':'d'*64,'fit_case_ids':['fit'],'warmup_case_ids':['fit'],
          'heldout_case_ids':['held'],'retention_case_ids':['old'],'settling_ticks':2,'stable_ticks':2,'min_heldout_score':0.,
          'zone_corridors':[{'zone':i,'samples':2,'min':0.,'max':1.} for i in range(2)],
          'feature_norm_corridors':{'mesh':{'samples':2,'min':0.,'max':100.}}}
    exported=export_module(c,'cortex/0',plan)
    candidate=make_candidate(exported,exported['base_weights'],learning_rule_id='external-probe',
        live_refinement_mode='chemistry_gain_only',pretrain_seconds=1.,training_case_ids=['fit'])
    def probe(core,case_id):
        f=tick(core).zone_event_frames[0]
        # Physical-event witness, not a language score or competence test.
        return {'score':float(f.spikes_by_zone.float().mean()),'eventful':bool(f.spikes_by_zone.any()),
                'observed_output':f.spikes_by_zone.clone()}
    def warm(core,ids,n):
        assert ids==('fit',)
        rows=[]; weights=frozen(core)
        for _ in range(n):
            t=time.perf_counter(); f=tick(core).zone_event_frames[0]
            rows.append({'tick':f.tick_id,'case_id':'fit','seconds':time.perf_counter()-t,
                'zones':[{'zone':i,'active':i in f.active_zone_ids,'rate':float(f.spikes_by_zone[i].float().mean())} for i in range(2)],
                'feature_norms':{'mesh':float(f.mesh_activity.norm())}})
        assert all(v==0 for v in changes(weights,frozen(core)).values())
        return rows
    result=run_staged_trial(c,exported,candidate,plan,probe=probe,advance_warmup=warm,
        evaluation_dataset_sha256=plan['dataset_sha256'],disposable=True)
    assert result['status']=='REJECTED_STAGED_GATES' and result['x_ticks'] is None
    assert result['all_tick_corridors']['pass'] and result['all_tick_corridors']['active_samples_by_zone']==[4,4]
    assert [r['tick'] for r in result['warmup_trace']]==[1,2,3,4]
    assert [g['pass'] for g in result['endpoint_gates']]==[True,False,False]
    assert not result['learning_during_trial'] and not result['assimilation_claimed'] and not result['online_continuation_tested']
    assert result['original_stage_state_restored'] and sha(c)==before
