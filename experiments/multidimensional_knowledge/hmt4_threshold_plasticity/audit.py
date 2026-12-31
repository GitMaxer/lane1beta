"""HMT-4 synthetic contract sweep, persistence and adverse controls."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import numpy as np
from ziwago.core import threshold_harmonic_plasticity as t
from test_native_causal_resonance import setup
from test_threshold_harmonic_plasticity import make_sweep,panels,chemistry


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    response=Counter()
    consolidation=Counter()
    readback=Counter()
    starts=[]
    caps=[]
    gains=[]
    max_delta_error=0.
    max_economy_error=0.
    raw_roundtrips=0
    state_roundtrips=0
    for seed in seeds:
        r,_,_,_,_,actions=setup(seed)
        action=actions[1]
        initial=t.initial_plasticity(r,tick=0,origin="synthetic")
        s=make_sweep(r,action)
        e=t.assess_sweep(r,s,target=10)
        response[e.status]+=1
        starts.append(e.bracket)
        for sample in s.samples:
            d=t.scaled_action(r,action,sample.fraction).native_delta
            realized=sample.probe.plus.cue-sample.probe.base.cue
            max_delta_error=max(max_delta_error,float(np.max(np.abs(realized-d))))
        restored,policy=t.restore_sweep_receipt(r,json.loads(json.dumps(t.export_sweep_receipt(r,s))),
                                                origin="synthetic")
        assert e==t.assess_sweep(r,restored,target=10,policy=policy)
        raw_roundtrips+=1
        for kwargs in (dict(threshold=.03125),dict(threshold=.5),dict(threshold=1.),
                       dict(kind="nonpersistent"),dict(kind="support_switch"),dict(kind="steal"),
                       dict(kind="route"),dict(kind="minus"),dict(kind="nonlocal_spike"),
                       dict(kind="reverse_gain"),dict(kind="sleep"),dict(kind="no_local_exposure"),
                       dict(kind="sham"),dict(kind="rollback"),dict(kind="smooth"),
                       dict(effect=-.05)):
            ev=t.assess_sweep(r,make_sweep(r,action,**kwargs),target=10)
            response[ev.status]+=1
            assert not ev.confirmed_levels
        state,rep=t.consolidate(r,initial,*panels(r,action))
        consolidation[rep.status]+=1
        assert rep.status=="potentiated" and np.count_nonzero(state.gains)==1
        caps.append(rep.step_budget)
        gains.append(rep.min_observed_gain)
        loaded=t.restore_engram_state(r,json.loads(json.dumps(t.export_engram_state(r,state))),
                                      origin="synthetic")
        assert loaded.identity==state.identity
        state_roundtrips+=1
        q=replace(action,source_id="later",source_tick=state.tick+1)
        c=chemistry(q.source_tick,float(q.source_tick))
        for st,ac,ch,origin in ((loaded,q,c,"synthetic"),(loaded,q,c,"native"),
            (loaded,replace(q,harmonic_delta=-q.harmonic_delta,native_delta=-q.native_delta),c,"synthetic"),
            (loaded,q,replace(c,atp=(.01,)*8),"synthetic")):
            rd=t.prepare_reactivation(r,st,ac,ch,cue_norm=1.,origin=origin)
            readback[rd.status]+=1
            assert (rd.action is not None)==(rd.status=="candidate_for_reprobe")
        new,rep2=t.consolidate(r,state,*panels(r,action,start=18,threshold=.0625))
        consolidation[rep2.status]+=1
        assert rep2.status=="economized"
        # This is modeled cue differential energy, NOT organism ATP usage.
        ratio=float(np.linalg.norm(action.native_delta*new.gains[2,1])**2/
                    np.linalg.norm(action.native_delta*state.gains[2,1])**2)
        max_economy_error=max(max_economy_error,abs(ratio-.25))
        good=panels(r,action)
        fit,held,protected,fresh,c=good
        for args in (panels(r,action,held_effect=-.05),
                     panels(r,action,fresh_kind="nonpersistent"),
                     panels(r,action,protect_kind="retention_harm"),
                     panels(r,action,protect_kind="eventless_protection"),
                     panels(r,action,threshold=.25),
                     (fit,fit,protected,fresh,c),
                     (fit,held,protected,fresh,replace(c,f_mod=0.))):
            denied,rec=t.consolidate(r,initial,*args)
            consolidation[rec.status]+=1
            assert denied is initial and rec.state_before==rec.state_after
        native=t.initial_plasticity(r,tick=0)
        denied,rec=t.consolidate(r,native,*good)
        consolidation[rec.status]+=1
        assert denied is native
    assert response["bracketed_threshold"]==len(seeds)
    assert sum(response.values())==17*len(seeds)
    assert consolidation["potentiated"]==consolidation["economized"]==len(seeds)
    assert sum(consolidation.values())==10*len(seeds)
    return {
        "origin":"synthetic_only",
        "native_execution":False,
        "native_plasticity_qualified":False,
        "seeds":seeds,
        "sweep_outcome_counts":dict(sorted(response.items())),
        "consolidation_outcome_counts":dict(sorted(consolidation.items())),
        "readback_outcome_counts":dict(sorted(readback.items())),
        "observed_constructed_brackets":starts,
        "max_realized_delta_absolute_error":max_delta_error,
        "modeled_step_budget_range":[min(caps),max(caps)],
        "constructed_min_observed_gain_range":[min(gains),max(gains)],
        "raw_receipt_roundtrips":raw_roundtrips,
        "engram_state_roundtrips":state_roundtrips,
        "economy_cue_squared_norm_ratio":.25,
        "max_ratio_error":max_economy_error,
        "note":"Known synthetic threshold laws on actual receiver differentials; fixed event fixtures and scores are not native language quality or measured physiology. Squared cue norm is not measured ATP."
    }


if __name__=="__main__":
    print(json.dumps(audit(),indent=2,sort_keys=True))
