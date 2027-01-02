"""Fresh immutable Map revision, external answer and safe conditional reuse."""
import argparse,json,math
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .extraction import _vector
from .navigation_clarification import ClarificationBudget
from .navigation_clarification_followup import issue_clarification_session,followup_clarification
from .test_navigation_clarification_followup import three_context_fixture,revise_case
from .test_navigation_clarification import actual_inventory,actual_branches,oracle,verify_tree

def independent_candidates(w,i,n):
    q=i.request;u=_vector(q.cue);hits={}
    for x in n.candidates:
        if q.active_zones and x.zone not in q.active_zones:continue
        if w.entities.get(x.subject)is None:continue
        score=max(-1.,min(1.,math.fsum(a*b for a,b in zip(u,_vector(x.vector)))))
        if score<q.min_score:continue
        k=(-score,x.subject,x.zone)
        if x.subject not in hits or k<hits[x.subject]:hits[x.subject]=k
    return tuple(x[1] for x in sorted(hits.values()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=3);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('random','balanced','hard_binary','mixed')
    cases=('unrelated','other_duplicate','other_changed','other_conflict','outside_branch_change','asked_scope','head_revision','schema_changed','stale_generation','bad_receipt','unknown_response','candidate_changed','score_changed','wrong_value_receipt','menu_source','no_receipt')
    accepted={'unrelated','other_duplicate','other_changed','other_conflict','outside_branch_change','no_receipt'}
    stable={'unrelated','other_duplicate','outside_branch_change','no_receipt'}
    caps=(8192,16384,24576,32768,49152,65536,1000000);rows=[];oracles=tree_checks=0
    for family,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=964300+family*100+j;n=(8,12,16)[j%3];depth=4 if kind=='hard_binary' else 3
            limits=ClarificationBudget(max_depth=depth)
            w,i,nav,menu=three_context_fixture(c,seed,n,kind)
            init=issue_clarification_session(binding,w,i,nav,menu=menu,token=object(),total_work_units=1000000,limits=limits)
            assert init.session is not None,init.result.reason
            asked=init.result.tree.question_index
            for z,case in enumerate(cases):
                x,ni,nn,nm,response=revise_case(c,w,i,nav,menu,init.result,case,seed*100+z)
                actual=independent_candidates(x,ni,nn)
                if case in accepted:
                    branches=actual_branches(actual_inventory(x,nm,actual)[asked],set(actual))
                    expected=tuple(s for s in actual if s in branches[response.value]);unused=tuple(q for j,q in enumerate(nm) if j!=asked);d=depth-1
                else:expected=actual;unused=nm;d=depth
                truth=oracle(x,unused,expected,d);oracles+=1
                for cap in caps:
                    for m in ('reuse','fresh'):
                        tok=object();issued=issue_clarification_session(binding,w,i,nav,menu=menu,token=tok,total_work_units=1000000,limits=limits,retain_structure=m=='reuse')
                        assert issued.session is not None
                        result=followup_clarification(issued.session,binding,x,ni,nn,menu=nm,response=response,token=tok,total_work_units=cap,method=m)
                        good=result.final_current_pin_verified
                        assert result.work_units<=cap and not result.identity_verified and not result.write_permitted and not result.execution_permitted
                        if good:
                            assert result.initial_candidates==actual and result.conditional_candidates==expected,(kind,case,result)
                            assert result.conditional_worst_remaining==truth,(kind,case,result.conditional_worst_remaining,truth)
                            assert verify_tree(x,nm,result.tree)==truth;tree_checks+=1
                            assert result.response_currently_observed==(case in accepted)
                            assert result.response_receipts_verified==(case in accepted and case!='no_receipt')
                            assert result.reused_structure==(m=='reuse' and case in stable),(kind,case,result.status)
                        else:assert result.tree is None
                        rows.append(dict(kind=kind,seed=seed,case=case,n=n,depth=depth,cap=cap,method=m,complete=int(good),reused=int(result.reused_structure),
                            observed=int(result.response_currently_observed),receipts=int(result.response_receipts_verified),
                            initial=len(actual),conditioned=len(expected) if good else len(actual),worst=result.conditional_worst_remaining if good else len(actual),
                            work=result.work_units,initial_issue=issued.issue_work,total_with_issue=result.work_units+issued.issue_work,
                            response_work=result.response_work,search_work=result.search_work,replay_work=result.independent_replay_work))
    summary=[]
    for group in (*kinds,*cases,'STABLE','CONDITIONAL_CHANGE','FULL_REPLAN','ALL'):
        for cap in caps:
            for m in ('reuse','fresh'):
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (group=='ALL' or group==r['kind'] or group==r['case'] or group=='STABLE' and r['case'] in stable or group=='CONDITIONAL_CHANGE' and r['case'] in accepted-stable or group=='FULL_REPLAN' and r['case'] not in accepted)]
                if not sub:continue
                good=[r for r in sub if r['complete']]
                summary.append(dict(group=group,cap=cap,method=m,attempts=len(sub),complete=len(good),reused=sum(r['reused'] for r in sub),
                    observed=sum(r['observed'] for r in sub),receipts=sum(r['receipts'] for r in sub),median_work=median(r['work'] for r in sub),
                    median_qualified_work=median(r['work'] for r in good) if good else None,
                    median_initial_issue=median(r['initial_issue'] for r in sub),median_total_with_issue=median(r['total_with_issue'] for r in good) if good else None,
                    median_response_work=median(r['response_work'] for r in good) if good else None,
                    median_search_work=median(r['search_work'] for r in good) if good else None,
                    median_replay_work=median(r['replay_work'] for r in good) if good else None,initial=sum(r['initial'] for r in sub),conditioned=sum(r['conditioned'] for r in sub),worst=sum(r['worst'] for r in sub)))
    pairs={}
    for r in rows:
        if r['cap']==1000000:pairs.setdefault((r['kind'],r['seed'],r['case']),{})[r['method']]=r
    paired_summary=[]
    for group in ('STABLE','CONDITIONAL_CHANGE','FULL_REPLAN','ALL',*kinds):
        sub=[(v['reuse'],v['fresh']) for k,v in pairs.items() if group=='ALL' or group=='STABLE' and k[2] in stable
            or group=='CONDITIONAL_CHANGE' and k[2] in accepted-stable or group=='FULL_REPLAN' and k[2] not in accepted
            or group==k[0] and k[2] in stable]
        diffs=[b['work']-a['work'] for a,b in sub]
        paired_summary.append(dict(group=group,attempts=len(sub),reuse_wins=sum(d>0 for d in diffs),reuse_losses=sum(d<0 for d in diffs),
            ties=sum(d==0 for d in diffs),median_saved_work=median(diffs),total_reuse_work=sum(a['work'] for a,b in sub),total_fresh_work=sum(b['work'] for a,b in sub),
            total_reuse_with_issue=sum(a['total_with_issue'] for a,b in sub),total_fresh_with_issue=sum(b['total_with_issue'] for a,b in sub)))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,original_maps=len(kinds)*a.seeds,independent_revised_maps=len(kinds)*a.seeds*len(cases),
                independent_current_set_oracles=oracles,equal_followup_work_trials=len(rows),actual_current_tree_replays=tree_checks,wrong_definitive=0,summary=summary,paired_summary=paired_summary)
    Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k not in ('summary','paired_summary')},indent=2));print(json.dumps([r for r in summary if r['group'] in ('ALL','STABLE','CONDITIONAL_CHANGE','FULL_REPLAN') and r['cap']==1000000],indent=2))
if __name__=='__main__':main()
