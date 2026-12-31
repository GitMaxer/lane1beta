"""HMT-5 deterministic synthetic audit; not a native qualification."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
import numpy as np
from ziwago.core import contextual_harmonic_atlas as x
from test_contextual_harmonic_atlas import Fixture,sequence_fixture


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    consolidation=Counter()
    reads=Counter()
    recurrence=Counter()
    distances=[]
    rows=[]
    for seed in seeds:
        f=Fixture(seed);r=f.r
        init=x.initial_atlas(r,tick=0,origin="synthetic")
        first,rep=x.consolidate_atlas(r,init,*f.panel())
        consolidation[rep.status]+=1
        assert rep.status=="born"
        second,rep=x.consolidate_atlas(r,first,*f.panel(start=18,context=64,
            threshold=.0625,protect=(0,64)))
        consolidation[rep.status]+=1
        assert rep.status=="born" and second.revision==2
        q0,q1=f.case(34,0),f.case(36,64)
        act0,act1=q0.learning.sweep.action,q1.learning.sweep.action
        assert np.array_equal(act0.harmonic_delta,act1.harmonic_delta)
        assert np.array_equal(act0.native_delta,act1.native_delta)
        d=x.context_distance(r,q0.context,q1.context)
        assert d.status=="comparable" and d.value==d.harmonic and d.value>.05
        assert d.events==d.chemistry==d.cue==0.
        distances.append(d.value)
        loaded=x.restore_atlas(r,json.loads(json.dumps(x.export_atlas(r,second))),origin="synthetic")
        assert loaded.identity==second.identity
        read0=x.retrieve(r,loaded,q0.context,act0,origin="synthetic")
        read1=x.retrieve(r,loaded,q1.context,act1,origin="synthetic")
        for rd,gain in ((read0,.125),(read1,.0625)):
            reads[rd.status]+=1
            assert rd.status=="candidate_for_reprobe" and rd.gain==gain
        assert read0.entry_id!=read1.entry_id
        assert first.slots[9][0].plasticity.identity==next(
            e.plasticity.identity for e in second.slots[9] if e.entry_id==read0.entry_id)
        novel=f.case(38,128)
        rd=x.retrieve(r,loaded,novel.context,novel.learning.sweep.action,origin="synthetic")
        reads[rd.status]+=1
        assert rd.status=="unknown_context"
        rd=x.retrieve(r,loaded,q0.context,act0)
        reads[rd.status]+=1
        assert rd.status=="mixed_origin"
        for state,args,expected in (
            (init,f.panel(held_context=64),"held_context_outside_radius"),
            (first,f.panel(start=18,context=64,protect=(64,64)),"incumbent_context_unprotected"),
            (first,f.panel(start=18,context=64,protect=(0,64),held_context=0),"cross_context_panel"),
            (second,f.panel(),"stale_context")):
            denied,rec=x.consolidate_atlas(r,state,*args)
            consolidation[rec.status]+=1
            assert rec.status==expected and denied is state and rec.before_sha==rec.after_sha
        for kind,gain,expected in (
            ("ok",.02,"positive_recurrent_response"),("ok",0.,"continuation_retained"),
            ("ok",-.02,"continuation_harm"),("eventless",.02,"continuation_eventless"),
            ("boundary",.02,"continuation_event_boundary"),
            ("broken_chain",.02,"unmatched_continuation"),("wrong_cue",.02,"unmatched_continuation")):
            seq=sequence_fixture(loaded,q0,read0,second_gain=gain,kind=kind)
            ev=x.assess_recurrence(r,loaded,q0.context,act0,read0,seq,target=10,continuation_target=10)
            recurrence[ev.status]+=1
            assert ev.status==expected
        rows.append(dict(seed=seed,geometry_distance=d.value,atlas_sha=second.identity,
                         gains=[read0.gain,read1.gain]))
    return dict(origin="synthetic_only",native_execution=False,native_atlas_qualified=False,
                seeds=list(seeds),context_births=consolidation["born"],
                same_local_delta_pairs=len(seeds),correct_context_gains=2*len(seeds),
                incumbent_identity_preserved=len(seeds),snapshot_roundtrips=len(seeds),
                geometry_distance_min=min(distances),geometry_distance_max=max(distances),
                consolidation=dict(consolidation),retrieval=dict(reads),
                two_window_diagnostic=dict(recurrence),per_seed=rows)


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,indent=2))
