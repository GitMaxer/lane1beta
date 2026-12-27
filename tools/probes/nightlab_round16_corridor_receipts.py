"""Exact prior/candidate evaluator A/B on one genuine native owner."""
import json
from copy import deepcopy
import torch
from test_nightlab_round16_corridor_receipts import (prior,BASE,digest,rows,native_phase_row)
from test_wave39_native_handoff import native_fixture,warmup,probe
from test_trainer_handoff import make_plan
from tools.probes.nightlab_round13_chem_twin import configure
from ziwago.organism import trainer_handoff as handoff


def main():
    old=prior(); c,p,e,b=native_fixture();anchor=digest(c);out={}
    for key,bad in [('bool',False),('float',0.),('tensor',torch.tensor(0))]:
        results={}
        for label,mod in [('prior',old),('candidate',handoff)]:
            reached=[]
            def malformed(core,ids,n):
                values=warmup(core,ids,n);reached.extend(v['tick'] for v in values)
                values[0]['zones'][0]['zone']=bad
                return values
            try:
                r=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=malformed,
                    evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
                status=r['status'];x=r['x_ticks'];err=None
            except mod.HandoffError as exc:status='REJECTED';x=None;err=str(exc)
            results[label]=dict(status=status,x=x,error=err,actual_tick_ids=reached,original_sha=anchor,restored_sha=digest(c))
            assert digest(c)==anchor
        out[key]=results
    normalized=[]
    for mod in (old,handoff):
        result=mod.run_staged_trial(c,e,b,p,probe=probe,advance_warmup=warmup,
            evaluation_dataset_sha256=p['dataset_sha256'],disposable=True)
        normalized.append({k:v for k,v in result.items() if not (k.startswith('measured_') or k=='total_trial_wall_seconds')})
        assert digest(c)==anchor
    # Combined R16 provenance patches extend the receipt. Verify the added
    # identities independently and compare only the pre-existing fields.
    comparable=deepcopy(normalized[1])
    pins={"source_export_sha256":handoff.data_sha256(e),"candidate_artifact_sha256":handoff.data_sha256(b)}
    assert {k:comparable.pop(k) for k in pins}==pins
    stage_pins={**pins,"candidate_payload_sha256":b["payload_sha256"]}
    assert {k:comparable["stage"].pop(k) for k in stage_pins}==stage_pins
    assert handoff.data_sha256(normalized[0])==handoff.data_sha256(comparable)
    valid=dict(prior_sha=handoff.data_sha256(normalized[0]),candidate_sha=handoff.data_sha256(comparable),restored_sha=digest(c),
               actual_tick_ids=[r['tick'] for r in normalized[1]['warmup_trace']],result=normalized[1])
    # One real NREM→REM crossing in a protected evaluation; compare same
    # captured receipt rather than independently regenerating physiology.
    c=configure(733,'boundary');before=digest(c);plan=make_plan();phase={}
    with c.evaluation_context():
        start=c.chemistry.tick;r=native_phase_row(c)
        phase['actual']=dict(pre='nrem',post=c.chemistry.phase,tick=r['tick'],receipt=r['chemistry_phase'])
        for key,bad in [('true','rem'),('stale','nrem'),('bad-enum','invalid'),('unknown',None)]:
            phase[key]={}
            for label,mod in [('prior',old),('candidate',handoff)]:
                fake=deepcopy(r);fake['chemistry_phase']=bad
                try:mod._validate_trace(c,plan,start,[fake],1);s='ADMITTED';error=None
                except mod.HandoffError as ex:s='REJECTED';error=str(ex)
                phase[key][label]=dict(status=s,error=error)
    phase['original_sha']=before;phase['restored_sha']=digest(c);assert before==digest(c)
    return dict(base=BASE,torch=torch.__version__,typed_zone_native=out,valid_native=valid,phase=phase)


if __name__=='__main__':print(json.dumps(main(),sort_keys=True,allow_nan=False))
