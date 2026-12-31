"""HMT9: controlled synthetic audit or actual small Flat acquisition campaign."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from test_native_harmonic_skill_binding import SkillFixture,s,native_smoke


def audit():
    seeds=(4,11,19,27,42,67,103,257)
    rows=[];controls=Counter();certs=0;protected_count=0;exact=0;restored=0
    for seed in seeds:
        z=SkillFixture(seed);certs+=len(z.bank.skills)
        held=[z.sequence_case(120+i*8,0,60+i) for i in range(2)]
        protected=[z.sequence_case(136+i*8,0,62+i,protected=True) for i in range(2)]
        fresh=[z.sequence_case(152+i*8,1,64+i) for i in range(2)]
        result=s.evaluate_panel(z.r,z.bank,held,protected,fresh)
        assert result.status=="qualified_unseen_sequence_binding",(seed,result.status)
        protected_count+=sum(e.exact[0] and e.exact[6] for e in result.protected)
        exact+=sum(e.exact[6] for e in result.held+result.fresh)
        for e in result.held+result.fresh:
            assert e.exact==(False,)*6+(True,False)
        book=s.restore_bank(z.r,json.loads(json.dumps(s.export_bank(z.r,z.bank))),origin="synthetic")
        assert book.identity==z.bank.identity;restored+=1
        for kind,expected in (("teacher","unmatched_autoregressive_chain"),("winner","choice_or_winner_mismatch"),
                              ("stop","non_native_stop"),("sham","sham_mismatch"),
                              ("wrong_choice","choice_or_winner_mismatch"),("nonlocal","nonlocal_matched_event_boundary")):
            case=z.sequence_case(170,0,70,kind=kind)
            ev=s.assess(z.r,book,case.boundary,case.observation,target=case.target)
            assert ev.status==expected,(seed,kind,ev.status);controls[expected]+=1
        from dataclasses import replace
        wrong=[replace(q,factors=held[0].factors) for q in fresh]
        assert s.evaluate_panel(z.r,book,held,protected,wrong).status=="joint_class_leakage"
        controls["joint_class_leakage"]+=1
        assert s.evaluate_panel(z.r,book,held,protected,[fresh[0],fresh[0]]).status=="reused_form_or_source_boundary"
        controls["reused_form_or_source_boundary"]+=1
        rows.append(dict(seed=seed,bank_sha=book.identity,atom_count=len(book.skills),
                        held_example=list(result.held[0].tokens),fresh_example=list(result.fresh[0].tokens),
                        arm_order=list(s.ARMS),native_execution=False))
    return dict(origin="synthetic_only",native_execution=False,native_skill_acquisition=False,
                seeds=list(seeds),independent_atomic_skills=certs,unseen_held_fresh_exact=exact,
                protected_exact_retained=protected_count,qualified_joint_panels=len(rows),
                snapshot_roundtrips=restored,adverse_controls=dict(controls),per_seed=rows,
                vocabulary_size=90,maximum_ticks_per_sequence=s.work_budget(s.Policy()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",action="store_true",help="actual 2 x 7 atomic attempts and free sequence, tiny CPU Flat")
    args=p.parse_args()
    print(json.dumps(native_smoke(full=True,raw=True) if args.native else audit(),sort_keys=True,indent=2))
