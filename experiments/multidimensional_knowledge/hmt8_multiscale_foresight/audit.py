"""Reproducible HMT8 controlled synthetic delayed-response audit, not native."""
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_multiscale_harmonic_foresight import ForesightFixture,f
import numpy as np


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    rows=[];controls=Counter();certs=0;covered=0;restored=0
    for seed in seeds:
        z=ForesightFixture(seed);book=z.book
        rng=np.random.default_rng(seed)
        effects=((.14,.11,.056,.055),(.047,.10,.115,.13))
        for tick,rank in ((76,0),(140,1)):
            offsets=(0.,.0004,-.0002,.0003,.0001,.0002,.00025)
            shift=float(rng.uniform(-.0001,.0001))
            cases=[z.case(tick+i*8,rank,tuple(v+shift+d for v in effects[rank])) for i,d in enumerate(offsets)]
            from test_adaptive_harmonic_planning import chemistry
            book,rep=z.qualify(book,cases[:2],cases[2:4],cases[4:6],cases[6],chemistry(tick+56,float(tick+56)))
            assert rep.status=="qualified",(seed,rep)
            certs+=1;covered+=3
            if rank==0:
                decision=z.choose(book,z.case(140))
                assert decision.horizon==1 and decision.candidate.action.plane==0
        payload=json.loads(json.dumps(f.export_atlas(z.r,z.atlas,book)))
        loaded=f.restore_atlas(z.r,z.atlas,payload,origin="synthetic")
        assert loaded.identity==book.identity;restored+=1
        decision=z.choose(loaded,z.case(204))
        assert decision.status=="certified_foresight" and decision.horizon==2 and decision.candidate.action.plane==3
        # The locally and immediately stronger candidate loses to the
        # delayed persistent counterfactual, from held/fresh covered bounds.
        early=z.assess(z.case(204,0));late=z.assess(z.case(204,1))
        assert early.candidate.strength>late.candidate.strength
        assert early.advantages[0][0]>late.advantages[0][0] and early.advantages[-1][0]<late.advantages[-1][0]
        for kind,expected in (("tail_impulse","intervention_in_untouched_tail"),("harm","multiscale_retention_harm"),
              ("sham","multiscale_prefix_mismatch"),("nonlocal","nonlocal_event_boundary"),
              ("chain","unmatched_multiscale_chain"),("terminal_clock","invalid_terminal_chemistry")):
            r=z.assess(z.case(204,kind=kind));assert r.status==expected,(seed,kind,r.status)
            controls[expected]+=1
        assert z.assess(z.case(204,effects=(.16,.13,.06,.044))).status=="terminal_advantage_missing"
        controls["terminal_advantage_missing"]+=1
        assert z.choose(z.book,z.case(204)).status=="abstain_no_certified_foresight"
        controls["abstain_no_certified_foresight"]+=1
        rows.append(dict(seed=seed,book_sha=book.identity,selected_plane=decision.candidate.action.plane,
                         earliest_supported_horizon=decision.horizon,score=decision.score,
                         conservative_floors=list(decision.lower),
                         immediate_candidate_frozen_advantages=[v[0] for v in early.advantages],
                         delayed_candidate_frozen_advantages=[v[0] for v in late.advantages]))
    return dict(origin="synthetic_only",native_execution=False,native_certificate_qualified=False,
                horizons=list(f.HORIZONS),work_per_rank=f.WORK_PER_RANK,seeds=list(seeds),
                qualified_certificates=certs,held_and_fresh_covered=covered,snapshot_roundtrips=restored,
                correct_delayed_choices=len(rows),adverse_controls=dict(controls),per_seed=rows)


if __name__=="__main__":print(json.dumps(audit(),sort_keys=True,indent=2))
