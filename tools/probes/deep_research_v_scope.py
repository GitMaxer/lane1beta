#!/usr/bin/env python3
"""Equal-budget scope judgments, fixed native W, true semantic contrasts."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_dual_role import make_core
from ziwago.research.scope_inventory import panel,FAMILIAR,CROSSED,CELLS,calibration_judgments,matched,score_scope,paired_variants,audit_protected_content
from ziwago.research.boundary_discovery import discover_boundaries,fit_discovered_scaffold
from ziwago.research.scope_policy import fit_scope_policy,scope_view
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.shared_probe import projector_binding
from ziwago.organism.trainer_handoff import data_sha256

ARMS=('positive_only','informative','unsafe_marker')


def label(cell):return ':'.join(map(str,cell))


def configure(core,ids,groups,seed):
    a=[c for c in groups['train1',*FAMILIAR] if c.mode=='note']
    b=[c for c in groups['fit_boundary',*CROSSED] if c.mode=='note']
    pairs=tuple((x.sequence.prompt,y.sequence.prompt) for x,y in matched(a,b))
    before=data_sha256(core.export_runtime_state())
    discovered,dsha=discover_boundaries(core,pairs)
    boundary,bsha=fit_discovered_scaffold(core,[c.sequence.prompt for c in a],discovered,expected_discovery_sha256=dsha)
    families,pos,inf=calibration_judgments(seed,groups)
    policies={name:fit_scope_policy(core,boundary,expected_boundary_sha256=bsha,judgments=judgments)
              for name,judgments in (('positive_only',pos),('informative',inf))}
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('input calibration changed owner')
    core.research_boundary_profile=boundary;core.research_boundary_profile_sha256=bsha
    return boundary,bsha,discovered,dsha,families,policies


def install(core,policies,arm):
    if arm not in ('positive_only','informative'):raise ValueError('unknown policy')
    p,sha=policies[arm];core.research_scope_policy=p;core.research_scope_policy_sha256=sha


def evaluate(core,groups,name,cell,policies,arm):
    cases=groups[name,*cell]
    if arm=='unsafe_marker':mode='role_marker'
    else:install(core,policies,arm);mode='scope_gate'
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=mode)
    return {**r,'scope_metrics':score_scope(cases,r,complete_families=name not in ('unknown','malformed'))}


def evaluate_group(core,groups,name,cells,policies,arm):
    out={label(c):evaluate(core,groups,name,c,policies,arm) for c in cells}
    paired={label(c):paired_variants(groups[name,*FAMILIAR],out[label(FAMILIAR)],groups[name,*c],out[label(c)])
            for c in cells if c!=FAMILIAR and FAMILIAR in cells}
    return dict(cells=out,paired=paired)


@torch.no_grad()
def run_seed(seed):
    start=time.monotonic();ids,offsets,groups=panel(seed);core=make_core(seed,ids);loop=core.spiking_language_loop
    boundary,bsha,discovery,dsha,families,policies=configure(core,ids,groups,seed)
    # Both policies must yield the SAME original sensory view on all training
    # suffix/A prompts. Train only positive_only, then freeze W for comparisons.
    view_matches=0
    with core.evaluation_context():
        for stage in range(1,4):
            for c in groups[f'train{stage}',*FAMILIAR]:
                install(core,policies,'positive_only');a=scope_view(core,c.sequence.prompt)
                install(core,policies,'informative');b=scope_view(core,c.sequence.prompt)
                if a[1]!=b[1]:raise RuntimeError('teaching sensory views not matched')
                view_matches+=1
    install(core,policies,'positive_only')
    training=[];ledger=None;reports={arm:{} for arm in ARMS};initial={arm:{} for arm in ARMS[:2]}
    comparisons=[]
    for stage in range(1,4):
        cases=groups[f'train{stage}',*FAMILIAR]
        install(core,policies,'positive_only')
        captures=[capture_training_sequence(core,c.sequence,query_preparation_mode='scope_gate') for c in cases]
        # Independent equal-state physical parity checks on two NOTE and two
        # SCOPE prompts; these control captures never enter the fit.
        install(core,policies,'informative')
        check=[capture_training_sequence(core,c.sequence,query_preparation_mode='scope_gate') for c in cases[:4]]
        if any(not torch.equal(a.features,b.features) or not torch.equal(a.targets,b.targets) or a.physical_ticks!=b.physical_ticks
                   for a,b in zip(captures[:4],check,strict=True)):
            raise RuntimeError('familiar teaching physiology differs between policies')
        comparisons.append(len(check))
        install(core,policies,'positive_only')
        ledger=advance_compact_projector(loop,captures,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        loop.w_projector.copy_(ledger['candidate']);w=projector_binding(loop)
        training.append(dict(stage=stage,captures=len(captures),eventful=sum(len(x.features) for x in captures),
                         eventless=sum(x.eventless_positions for x in captures),physical_ticks=sum(x.physical_ticks for x in captures),
                         parity_control_captures=len(check),parity_control_ticks=sum(x.physical_ticks for x in check)))
        for arm in ARMS[:2]:
            names=[f'seen{stage}'] if stage<3 else ['seen1','seen2','seen3']
            out={g:evaluate_group(core,groups,g,(FAMILIAR,CROSSED),policies,arm) for g in names}
            initial[arm][f'seen{stage}']=out[f'seen{stage}']
            retain={}
            if stage==3:
                out['development']=evaluate_group(core,groups,'development',(FAMILIAR,),policies,arm)
                out['reserve']=evaluate_group(core,groups,'reserve',CELLS,policies,arm)
                out['unknown']=evaluate_group(core,groups,'unknown',(CROSSED,),policies,arm)
                out['malformed']=evaluate_group(core,groups,'malformed',(CROSSED,),policies,arm)
                retain={g:{label(c):retention_compare(initial[arm][g]['cells'][label(c)],out[g]['cells'][label(c)])
                           for c in (FAMILIAR,CROSSED)} for g in ('seen1','seen2')}
            reports[arm][f'stage{stage}']=dict(groups=out,retention=retain)
        if stage==3:
            reports['unsafe_marker']['stage3']=dict(groups={
                'reserve':evaluate_group(core,groups,'reserve',CELLS,policies,'unsafe_marker'),
                'unknown':evaluate_group(core,groups,'unknown',(CROSSED,),policies,'unsafe_marker'),
                'malformed':evaluate_group(core,groups,'malformed',(CROSSED,),policies,'unsafe_marker')},retention={})
        if projector_binding(loop)!=w:raise RuntimeError('scope evaluation changed W')
        print(seed,'stage',stage,'captures',len(captures),'physical parity',len(check),flush=True)
    return dict(seed=seed,offsets=offsets,token_ids=ids,boundary=boundary,boundary_sha256=bsha,
                discovery=discovery,discovery_sha256=dsha,judgment_families=families,
                policies={a:dict(profile=p,sha256=s) for a,(p,s) in policies.items()},
                matched_training_views=view_matches,matched_physical_control_captures=sum(comparisons),
                training=training,reports=reports,final_projector_sha256=w,frozen_evaluation_weights=True,
                elapsed_seconds=time.monotonic()-start,release_permitted=False)


def compare_policies(cases,a,b):
    old={r['case_id']:r for r in a['rows']};new={r['case_id']:r for r in b['rows']}
    if set(old)!=set(new) or set(old)!={c.sequence.case_id for c in cases}:
        raise ValueError('unmatched policy comparison')
    out={}
    for c in cases:
        k=c.sequence.case_id;x,y=old[k],new[k]
        stats=out.setdefault(c.mode,dict(cases=0,retained_exact=0,gained=0,lost=0,same_outputs=0,same_pole=0))
        stats['cases']+=1
        stats['retained_exact']+=int(x['completed_exact'] and y['completed_exact'])
        stats['gained']+=int(not x['completed_exact'] and y['completed_exact'])
        stats['lost']+=int(x['completed_exact'] and not y['completed_exact'])
        stats['same_outputs']+=int(tuple(x['decision_ids'])==tuple(y['decision_ids']))
        stats['same_pole']+=int(x['research_role_boundary']['chosen_pole_sha256']==y['research_role_boundary']['chosen_pole_sha256'])
    return out


def gate(reports):
    pos=reports['positive_only']['stage3']['groups'];inf=reports['informative']['stage3']['groups']
    reasons=[]
    for cell in CELLS:
        key=label(cell);a=pos['reserve']['cells'][key];b=inf['reserve']['cells'][key]
        am,bm=a['scope_metrics'],b['scope_metrics']
        if bm['protected_false_deletions']:reasons.append(f'{key}:protected_false_deletion')
        if bm['fallback_cases']:reasons.append(f'{key}:known_mode_fallback')
        if bm['mode_pair_exact']<am['mode_pair_exact']:reasons.append(f'{key}:semantic_pair_regression')
        if b['eventless']>a['eventless']:reasons.append(f'{key}:eventless_regression')
        if b['learned_eos']<a['learned_eos']:reasons.append(f'{key}:eos_regression')
        old={r['case_id']:r for r in a['rows']};new={r['case_id']:r for r in b['rows']}
        if set(old)!=set(new):raise ValueError('unmatched scope gate cases')
        if any(old[k]['completed_exact'] and not new[k]['completed_exact'] for k in old):
            reasons.append(f'{key}:lost_correct_case')
        if b['exact']!=b['cases']:reasons.append(f'{key}:incomplete_novel_composition')
    for stage,names in (('stage1',('seen1',)),('stage2',('seen2',)),('stage3',('seen1','seen2','seen3'))):
        a=reports['positive_only'][stage]['groups'];b=reports['informative'][stage]['groups']
        for name in names:
            for cell in (label(FAMILIAR),label(CROSSED)):
                old={r['case_id']:r for r in a[name]['cells'][cell]['rows']}
                new={r['case_id']:r for r in b[name]['cells'][cell]['rows']}
                if set(old)!=set(new):raise ValueError('unmatched old scope cases')
                if any(old[k]['completed_exact'] and not new[k]['completed_exact'] for k in old):
                    reasons.append(f'{stage}/{name}/{cell}:lost_prior_policy_correct')
    for name in ('unknown','malformed'):
        m=inf[name]['cells'][label(CROSSED)]['scope_metrics']
        if m['protected_false_deletions'] or m['fallback_cases']!=m['protected_cases']:
            reasons.append(f'{name}:unsafe_fallback')
    for name,entries in reports['informative']['stage3']['retention'].items():
        for c,r in entries.items():
            if not r['baseline_correct'] or r['lost_correct'] or r['eos_delta']<0 or r['eventless_delta']>0:
                reasons.append(f'{name}/{c}:retention_veto')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)


def export_evidence(report,directory):
    if [r['seed'] for r in report['results']]!=report['seeds'] or len(set(report['seeds']))!=len(report['seeds']):
        raise ValueError('incomplete scope panel')
    rows=[];results=[]
    for arm in report['results']:
        seed=arm['seed'];token_ids,_,groups=panel(seed);metrics={}
        for policy,stages in arm['reports'].items():
            metrics[policy]={}
            for stage,entry in stages.items():
                group_metrics={}
                for name,g in entry['groups'].items():
                    group_metrics[name]=dict(cells={},paired=g['paired'])
                    for cell,r in g['cells'].items():
                        p,m=cell.split(':');cases=groups[name,p,int(m)]
                        if score_scope(cases,r,complete_families=name not in ('unknown','malformed'))!=r['scope_metrics']:
                            raise ValueError('unverified scope metrics')
                        by={c.sequence.case_id:c for c in cases}
                        for row in r['rows']:
                            c=by[row['case_id']];receipt=row['research_role_boundary']
                            rows.append(dict(seed=seed,policy=policy,stage=stage,group=name,cell=cell,semantic_mode=c.mode,
                                case_id=row['case_id'],prompt=c.sequence.prompt,expected_ids=' '.join(map(str,row['expected_ids'])),
                                decision_ids=' '.join(map(str,row['decision_ids'])),observed_output=row['observed_output'],
                                completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],physical_ticks=row['physical_ticks'],
                                eventless_decisions=row['eventless_decisions'],scope_action=receipt.get('scope_action','marker_only'),
                                kept_positions=' '.join(map(str,receipt['kept_positions'])),
                                chosen_pole_sha256=receipt['chosen_pole_sha256'],fallback_reason=receipt['fallback_reason'] or ''))
                        audit=audit_protected_content(cases,r,token_ids)
                        if (audit['protected_cases']!=r['scope_metrics']['protected_cases'] or
                                audit['protected_content_missing']!=r['scope_metrics']['protected_false_deletions']):
                            raise ValueError('scope content differs from original position audit')
                        group_metrics[name]['cells'][cell]={**{k:v for k,v in r.items() if k!='rows'},'protected_content_audit':audit}
                metrics[policy][stage]=dict(groups=group_metrics,retention=entry['retention'])
        reserve_a=arm['reports']['positive_only']['stage3']['groups']['reserve']['cells']
        reserve_b=arm['reports']['informative']['stage3']['groups']['reserve']['cells']
        paired={label(c):compare_policies(groups['reserve',*c],reserve_a[label(c)],reserve_b[label(c)]) for c in CELLS}
        results.append({**{k:v for k,v in arm.items() if k!='reports'},'metrics':metrics,
                        'reserve_policy_comparison':paired,'gate':gate(arm['reports'])})
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[97,98,99])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        r=run_seed(seed);results.append(r)
        for arm in ARMS:
            res=r['reports'][arm]['stage3']['groups']['reserve']['cells']
            print(seed,arm,'reserve',[(k,v['exact'],v['scope_metrics']['protected_false_deletions'],v['scope_metrics']['mode_pair_exact']) for k,v in res.items()],flush=True)
        report=dict(schema='ziwago.research.scope.v1',seeds=args.seeds,results=results,release_permitted=False)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
