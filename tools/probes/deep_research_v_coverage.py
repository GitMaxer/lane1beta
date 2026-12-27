#!/usr/bin/env python3
"""Coverage × mixed readout diagnostic with fixed physical teaching rows."""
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
from tools.probes.deep_research_v_scope import make_core,configure,install
from ziwago.research.scope_inventory import FAMILIAR,CROSSED,score_scope,paired_variants
from ziwago.research.scope_coverage import expanded_panel,matched_receipts,fit_coverage_arms,feature_geometry,teacher_geometry,MODES
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.shared_probe import projector_binding

ARMS=('shared_sparse','shared_sparse_mass','shared_full','isolated_sparse','isolated_full')


def label(cell):return ':'.join(map(str,cell))


def combine(cases,reports):
    """Merge external *diagnostic panels*, never route a native decoder."""
    by={r['case_id']:r for x in reports for r in x['rows']}
    if len(by)!=sum(len(x['rows']) for x in reports) or set(by)!={c.sequence.case_id for c in cases}:
        raise ValueError('unmatched diagnostic rollout inventory')
    rows=[by[c.sequence.case_id] for c in cases]
    return dict(rows=rows,cases=len(rows),exact=sum(r['completed_exact'] for r in rows),
                first_correct=sum(r['first_correct'] for r in rows),learned_eos=sum(r['learned_eos'] for r in rows),
                immediate_eos=sum(r['immediate_eos'] for r in rows),eventless=sum(bool(r['eventless_decisions']) for r in rows),
                position_correct=sum(r['position_correct'] for r in rows),compared_tokens=sum(r['compared_tokens'] for r in rows),
                physical_ticks=sum(r['physical_ticks'] for r in rows),query_preparation_mode='scope_gate',release_permitted=False)


def evaluate(core,cases,weights):
    loop=core.spiking_language_loop
    if set(weights)=={'shared'}:
        loop.w_projector.copy_(weights['shared'])
        r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    else:
        if set(weights)!=set(MODES):raise ValueError('unsupported diagnostic W')
        # Separate offline experiments, one W and fixed prompt inventory each.
        # Nothing selects a matrix in the native generator at inference.
        parts=[]
        for mode in MODES:
            loop.w_projector.copy_(weights[mode])
            subset=[c.sequence for c in cases if c.mode==mode]
            parts.append(score_closed_loop(core,subset,query_preparation_mode='scope_gate'))
        r=combine(cases,parts)
    return {**r,'scope_metrics':score_scope(cases,r)}


@torch.no_grad()
def run_seed(seed):
    start=time.monotonic();ids,offsets,base,groups=expanded_panel(seed)
    core=make_core(seed,ids);loop=core.spiking_language_loop
    boundary,bsha,discovery,dsha,families,policies=configure(core,ids,base,seed)
    install(core,policies,'informative')
    observations=[];training=[];reports={arm:{} for arm in ARMS};initial={}
    for stage in range(1,4):
        cases=groups[f'train{stage}',*FAMILIAR]
        # All rows observed on the previous full-shared owner (not per-arm).
        captures=[capture_training_sequence(core,c.sequence,query_preparation_mode='scope_gate') for c in cases]
        observations.extend(matched_receipts(cases,captures,loop))
        arms=fit_coverage_arms(loop,observations)
        training.append(dict(stage=stage,captures=len(captures),eventful=sum(len(x.features) for x in captures),
            eventless=sum(x.eventless_positions for x in captures),physical_ticks=sum(x.physical_ticks for x in captures),
            cumulative_full=len(observations),cumulative_sparse=sum(c.family%2==0 for c,_ in observations),
            geometry=feature_geometry(observations),teacher=teacher_geometry(loop,observations,arms)))
        if stage in (1,3):
            for arm,weights in arms.items():
                known=evaluate(core,groups['seen1',*CROSSED],weights)
                if stage==1:
                    initial[arm]=known;reports[arm]['stage1']={'known_A_crossed':known}
                else:
                    results={'known_A_crossed':known,'retention_A':retention_compare(initial[arm],known)}
                    for cell in (FAMILIAR,CROSSED):
                        results[label(cell)]=evaluate(core,groups['reserve',*cell],weights)
                    results['paired_reserve']=paired_variants(groups['reserve',*FAMILIAR],results[label(FAMILIAR)],
                        groups['reserve',*CROSSED],results[label(CROSSED)])
                    reports[arm]['stage3']=results
        # Restore the predeclared common capture owner for the next stage.
        loop.w_projector.copy_(arms['shared_full']['shared'])
        print(seed,'stage',stage,'physical captures',len(captures),flush=True)
    return dict(seed=seed,offsets=offsets,token_ids=ids,scope_policy_sha256=policies['informative'][1],
                training=training,reports=reports,common_capture_owner='shared_full',elapsed_seconds=time.monotonic()-start,
                delivery_routing_claimed=False,release_permitted=False)


def compare_rows(cases,old,new):
    a={r['case_id']:r for r in old['rows']};b={r['case_id']:r for r in new['rows']}
    if set(a)!=set(b) or set(a)!={c.sequence.case_id for c in cases}:raise ValueError('unmatched paired comparison')
    out={}
    for c in cases:
        k=c.sequence.case_id;x,y=a[k],b[k]
        if tuple(x['expected_ids'])!=c.sequence.target_ids or tuple(y['expected_ids'])!=c.sequence.target_ids:
            raise ValueError('mismatched target receipt')
        r=out.setdefault(c.mode,dict(cases=0,gained=0,lost=0,retained=0))
        r['cases']+=1;r['gained']+=int(not x['completed_exact'] and y['completed_exact'])
        r['lost']+=int(x['completed_exact'] and not y['completed_exact'])
        r['retained']+=int(x['completed_exact'] and y['completed_exact'])
    return out


def shared_full_gate(reports):
    """Single-decoder candidate only; isolated oracle arms cannot pass release."""
    reasons=[]
    full=reports['shared_full']['stage3']
    for cell in (label(FAMILIAR),label(CROSSED)):
        b=full[cell];bm=b['scope_metrics']
        for arm in ('shared_sparse','shared_sparse_mass'):
            a=reports[arm]['stage3'][cell];am=a['scope_metrics']
            ar={r['case_id']:r for r in a['rows']};br={r['case_id']:r for r in b['rows']}
            if set(ar)!=set(br):raise ValueError('unmatched coverage gate cases')
            if b['exact']<=a['exact']:reasons.append(f'{cell}/{arm}:no_exact_improvement')
            if any(ar[k]['completed_exact'] and not br[k]['completed_exact'] for k in ar):
                reasons.append(f'{cell}/{arm}:lost_correct_case')
            if b['learned_eos']<a['learned_eos'] or b['eventless']>a['eventless']:
                reasons.append(f'{cell}/{arm}:event_or_eos_regression')
            for metric in ('mode_pair_exact','operation_pair_exact','quadruple_exact'):
                if bm[metric]<am[metric]:reasons.append(f'{cell}/{arm}:{metric}_regression')
        if bm['protected_false_deletions'] or bm['fallback_cases']:reasons.append(f'{cell}:scope_veto')
        if b['exact']!=b['cases']:reasons.append(f'{cell}:incomplete_novel_composition')
    retain=full['retention_A']
    if not retain['baseline_correct'] or retain['lost_correct'] or retain['eos_delta']<0 or retain['eventless_delta']>0:
        reasons.append('known_A_crossed:retention_veto')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)


def export_evidence(report,directory):
    if [r['seed'] for r in report['results']]!=report['seeds'] or len(set(report['seeds']))!=len(report['seeds']):
        raise ValueError('incomplete coverage panel')
    rows=[];results=[]
    contrasts=(('shared_sparse','shared_full'),('shared_sparse_mass','shared_full'),
               ('shared_sparse','shared_sparse_mass'),('shared_sparse','isolated_sparse'),
               ('shared_full','isolated_full'),('isolated_sparse','isolated_full'))
    for arm in report['results']:
        seed=arm['seed'];_,_,_,groups=expanded_panel(seed);metrics={}
        for name,stages in arm['reports'].items():
            metrics[name]={}
            for stage,entry in stages.items():
                packed={}
                for cell,r in entry.items():
                    if cell in ('retention_A','paired_reserve'):packed[cell]=r;continue
                    if cell=='known_A_crossed':cases=groups['seen1',*CROSSED]
                    else:
                        p,m=cell.split(':');cases=groups['reserve',p,int(m)]
                    if score_scope(cases,r)!=r['scope_metrics']:raise ValueError('scope aggregate mismatch')
                    by={c.sequence.case_id:c for c in cases}
                    for row in r['rows']:
                        c=by[row['case_id']]
                        rows.append(dict(seed=seed,arm=name,stage=stage,cell=cell,semantic_mode=c.mode,
                            orientation=c.family%2,case_id=row['case_id'],prompt=c.sequence.prompt,
                            expected_ids=' '.join(map(str,row['expected_ids'])),decision_ids=' '.join(map(str,row['decision_ids'])),
                            observed_output=row['observed_output'],completed_exact=row['completed_exact'],
                            finish_reason=row['finish_reason'],physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions']))
                    packed[cell]={k:v for k,v in r.items() if k!='rows'}
                metrics[name][stage]=packed
        pairwise={f'{a}->{b}':{label(cell):compare_rows(groups['reserve',*cell],
            arm['reports'][a]['stage3'][label(cell)],arm['reports'][b]['stage3'][label(cell)]) for cell in (FAMILIAR,CROSSED)}
            for a,b in contrasts}
        results.append({**{k:v for k,v in arm.items() if k!='reports'},'metrics':metrics,'paired_diagnostics':pairwise,
                        'shared_full_gate':shared_full_gate(arm['reports'])})
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[107,108,109])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        r=run_seed(seed);results.append(r)
        for arm in ARMS:
            m=r['reports'][arm]['stage3'][label(CROSSED)]['scope_metrics']
            print(seed,arm,'joint reserve',[(k,v['exact'],v['cases']) for k,v in m['by_mode'].items()],flush=True)
        report=dict(schema='ziwago.research.scope_coverage.v1',seeds=args.seeds,arms=list(ARMS),results=results,release_permitted=False)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
