"""Actual single-module cross-slot owner alias limitation, offline only."""
import copy,json
import torch
from tools.probes.nightlab_round05_native_response import fixture
from ziwago.organism.trainer_handoff import export_module,make_candidate,stage_module,HandoffError,data_sha256
from test_trainer_handoff import make_plan

def run():
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    try:
        a,b=[z.w_ff for z in c.moe_cortex.columns[:2]]
        b.w_slow=a.w_slow.view_as(a.w_slow)
        before=data_sha256(c.export_runtime_state());v=a.w_slow._version
        plan=make_plan()
        plan['zone_corridors']=[dict(zone=z,min=0.,max=1.,samples=2) for z in range(3)]
        x=export_module(c,'cortex/0',plan)
        assert data_sha256(c.export_runtime_state())==before
        p=copy.deepcopy(x['base_weights'])
        con=x['constraints']['w_ff'];idx=con['mutable'].flatten().nonzero().flatten()[0].item()
        old=float(p['w_ff'].view(-1)[idx]);new=con['high'] if old!=con['high'] else con['low']
        p['w_ff'].view(-1)[idx]=new
        assert float(p['w_ff'].view(-1)[idx])!=old
        can=make_candidate(x,p,learning_rule_id='fixture',live_refinement_mode='chemistry_gain_only',pretrain_seconds=1.,training_case_ids=plan['fit_case_ids'])
        entered=False;error=None
        try:
            with stage_module(c,x,can,disposable=True):entered=True
        except HandoffError as exc:error=str(exc)
        after=data_sha256(c.export_runtime_state())
        assert after==before and not entered
        return dict(scope='Single selected module, cross-slot known owner alias, disposable tiny CPU diagnostic',
            cross_slot_overlap=True,distinct_objects=a.w_slow is not b.w_slow,export_accepted=True,
            stage_entered=entered,error=error,original_sha=before,restored_sha=after,
            shared_version_delta=a.w_slow._version-v,original_weight=old,proposed_weight=float(p['w_ff'].view(-1)[idx]))
    finally:c.close()

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
