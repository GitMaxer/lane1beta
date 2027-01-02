"""Fresh actual HKB clarification minimax vs strong question-order controls."""
import argparse,json
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .navigation_clarification import clarify_navigation,ClarificationBudget
from .test_navigation_clarification import fixture,oracle,verify_tree,actual_inventory

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=5);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('random','balanced','same','source_conflict','multivalue','mixed','different_head','many_roles','trap')
    caps=(8192,16384,24576,32768,49152,65536,1000000);methods=('exact','bounded_exact','greedy','role_order')
    rows=[];oracles=tree_checks=branches=wildcards=abstentions=0
    for i,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=960200+i*100+j;n=(8,16)[j%2] if kind=='trap' else (6,8,12,16)[j%4]
            w,intent,nav,menu=fixture(c,seed,n,kind)
            for depth in (1,2,3):
                limits=ClarificationBudget(max_depth=depth)
                baseline=clarify_navigation(binding,w,intent,nav,menu=menu,total_work_units=1000000,method='exact',limits=limits)
                assert baseline.final_current_pin_verified,baseline.reason
                assert len(baseline.tree.candidates)==n
                truth=oracle(w,menu,baseline.tree.candidates,depth);oracles+=1
                assert baseline.conditional_worst_remaining==truth
                # Actual independent slot inventory, no candidate truth/identity
                # inference even if a conditional answer branch is singleton.
                inventory=actual_inventory(w,menu,baseline.tree.candidates)
                if depth==3:
                    wildcards+=sum(v is None for inv in inventory for v in inv.values())
                for cap in caps:
                    for m in methods:
                        r=clarify_navigation(binding,w,intent,nav,menu=menu,total_work_units=cap,method=m,limits=limits)
                        assert r.work_units<=cap and not r.identity_verified and not r.write_permitted and not r.execution_permitted
                        good=r.final_current_pin_verified
                        if good:
                            assert r.conditional_worst_remaining>=truth
                            if m in ('exact','bounded_exact'):assert r.conditional_worst_remaining==truth
                            assert verify_tree(w,menu,r.tree)==r.conditional_worst_remaining;tree_checks+=1
                            def verify(t):
                                nonlocal branches,abstentions
                                assert t.abstain_candidates==t.candidates
                                abstentions+=1
                                for _,child in t.observed_children:
                                    branches+=1;verify(child)
                            verify(r.tree)
                        else:assert r.tree is None
                        rows.append(dict(kind=kind,n=n,depth=depth,cap=cap,method=m,complete=int(good),
                            worst=r.conditional_worst_remaining if good else n,truth=truth,improved=int(good and r.conditional_worst_remaining<n),
                            work=r.work_units,nav_work=r.navigation.work_units,menu_work=r.menu_work,tree_work=r.tree_work,search_work=r.search_work,replay_work=r.independent_replay_work,states=r.states,nodes=r.output_nodes,
                            gap=(r.conditional_worst_remaining-truth) if good else None))
    summary=[]
    for kind in (*kinds,'ALL'):
        for depth in (1,2,3,'ALL'):
            for cap in caps:
                for m in methods:
                    sub=[r for r in rows if r['cap']==cap and r['method']==m and (kind=='ALL' or r['kind']==kind) and (depth=='ALL' or r['depth']==depth)]
                    good=[r for r in sub if r['complete']]
                    summary.append(dict(kind=kind,depth=depth,cap=cap,method=m,attempts=len(sub),complete=len(good),initial=sum(r['n'] for r in sub),
                         worst=sum(r['worst'] for r in sub),improved=sum(r['improved'] for r in sub),
                         suboptimal=sum(r['gap']>0 for r in good),conditional_gap=sum(r['gap'] for r in good),
                         median_work=median(r['work'] for r in sub),median_qualified_work=median(r['work'] for r in good) if good else None,
                         median_tree_work=median(r['tree_work'] for r in good) if good else None,
                         median_search_work=median(r['search_work'] for r in good) if good else None,
                         median_replay_work=median(r['replay_work'] for r in good) if good else None,
                         median_states=median(r['states'] for r in good) if good else None))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,actual_maps=len(kinds)*a.seeds,independent_exhaustive_set_oracles=oracles,
                same_total_trials=len(rows),actual_current_tree_replays=tree_checks,observed_answer_branch_checks=branches,
                unanswered_full_state_checks=abstentions,actual_unresolved_wildcard_slots=wildcards,wrong_definitive=0,summary=summary)
    Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k!='summary'},indent=2));print(json.dumps([r for r in summary if r['kind']=='ALL' and r['depth']=='ALL'],indent=2))
if __name__=='__main__':main()
