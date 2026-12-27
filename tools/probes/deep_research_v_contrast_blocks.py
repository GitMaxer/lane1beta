#!/usr/bin/env python3
"""Equal-cost contrast-complete acquisition versus dispersed input design."""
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
from tools.probes.deep_research_v_active_coverage import coverage_audit,compare_rows
from ziwago.research.scope_inventory import FAMILIAR,CROSSED,score_scope,paired_variants
from ziwago.research.scope_coverage import expanded_panel,matched_receipts
from ziwago.research.active_coverage import input_options,select_inputs,capture_with_cost
from ziwago.research.contrast_blocks import select_blocks,audit_distributed,closure_metrics
from ziwago.research.native_continual import score_closed_loop,retention_compare,compute_projector_proposal
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256

ARMS=('dispersed_doptimal','complete_random','complete_graph','hybrid_graph','full')


def label(cell):return ':'.join(map(str,cell))


def evaluate(core,cases):
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    return {**r,'scope_metrics':score_scope(cases,r),'closure':closure_metrics(cases,r)}


def select(core,options,arm,seed,stage,graph_prior,geometry_prior):
    if arm=='dispersed_doptimal':
        r=select_inputs(core,options,arm='doptimal',seed=seed,stage=stage,prior=geometry_prior)
        state,audit=audit_distributed(core,options,r['selected_ids'],graph_prior)
        r['report'].update(audit)
        return r['selected_ids'],state,r['gram'],r['report']
    r=select_blocks(core,options,arm=arm,seed=seed,stage=stage,prior=graph_prior)
    return r['selected_ids'],r['state'],None,r['report']


@torch.no_grad()
def run_arm(seed,arm):
    start=time.monotonic();ids,offsets,base,groups=expanded_panel(seed)
    core=make_core(seed,ids);loop=core.spiking_language_loop
    boundary,bsha,discovery,dsha,families,policies=configure(core,ids,base,seed);install(core,policies,'informative')
    graph_prior=None;geometry_prior=None;ledger=None;all_captures=[];training=[];reports={}
    for stage in range(1,4):
        pool=groups[f'train{stage}',*FAMILIAR];options=input_options(pool)
        before=data_sha256(core.export_runtime_state())
        chosen,graph_prior,geometry_prior,selection=select(core,options,arm,seed,stage,graph_prior,geometry_prior)
        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('selector changed owner')
        keep=set(chosen);cases=[c for c in pool if c.sequence.case_id in keep]
        observed=[];cost=[]
        for c in cases:
            r,ticks=capture_with_cost(core,c.sequence);observed.append(r);cost.append(ticks)
        matched_receipts(cases,observed,loop);all_captures.extend(observed)
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        clean=compute_projector_proposal(loop,all_captures)
        if not torch.equal(ledger['candidate'],clean['candidate']):raise RuntimeError('compact/clean contrast-block readout mismatch')
        loop.w_projector.copy_(ledger['candidate'])
        training.append(dict(stage=stage,selection=selection,coverage=coverage_audit(cases),captures=len(observed),
            selected_case_ids=chosen,eventful=sum(len(x.features) for x in observed),
            eventless=sum(x.eventless_positions for x in observed),
            teacher_ticks=sum(t['teacher_ticks'] for t in cost),exploratory_ticks=sum(t['exploratory_ticks'] for t in cost),
            physical_acquisition_ticks=sum(t['physical_acquisition_ticks'] for t in cost),
            ledger_tensor_bytes=ledger['persistent_tensor_bytes'],clean_rebuild_bit_exact=True))
        if stage==1:reports['stage1']={'known_A_crossed':evaluate(core,groups['seen1',*CROSSED])}
        if stage==3:
            known=evaluate(core,groups['seen1',*CROSSED]);a=evaluate(core,groups['reserve',*FAMILIAR]);b=evaluate(core,groups['reserve',*CROSSED])
            reports['stage3']={'known_A_crossed':known,'retention_A':retention_compare(reports['stage1']['known_A_crossed'],known),
                label(FAMILIAR):a,label(CROSSED):b,'paired_reserve':paired_variants(
                    groups['reserve',*FAMILIAR],a,groups['reserve',*CROSSED],b)}
        print(seed,arm,'stage',stage,'complete',selection['complete_blocks'],'partial',selection['partial_blocks'],
              'atoms',selection['graph']['current_atom_coverage'],'acq ticks',training[-1]['physical_acquisition_ticks'],flush=True)
    return dict(seed=seed,arm=arm,offsets=offsets,token_ids=ids,scope_policy_sha256=policies['informative'][1],
                training=training,reports=reports,elapsed_seconds=time.monotonic()-start,release_permitted=False)


def gate(arms,candidate):
    reasons=[];a=arms[candidate]['reports']['stage3']
    for cell in (label(FAMILIAR),label(CROSSED)):
        b=a[cell];bm=b['scope_metrics']
        for control in ('dispersed_doptimal','complete_random'):
            if candidate==control:continue
            old=arms[control]['reports']['stage3'][cell]
            x={r['case_id']:r for r in old['rows']};y={r['case_id']:r for r in b['rows']}
            if set(x)!=set(y):raise ValueError('unmatched block reserve')
            if b['exact']<=old['exact']:reasons.append(f'{cell}/{control}:no_exact_improvement')
            if any(x[k]['completed_exact'] and not y[k]['completed_exact'] for k in x):reasons.append(f'{cell}/{control}:lost_correct_case')
            if b['closure']['complete_blocks_exact']<old['closure']['complete_blocks_exact'] or b['closure']['orientation_pair_exact']<old['closure']['orientation_pair_exact']:
                reasons.append(f'{cell}/{control}:closure_regression')
            if b['learned_eos']<old['learned_eos'] or b['eventless']>old['eventless']:reasons.append(f'{cell}/{control}:event_or_eos_regression')
        if bm['protected_false_deletions'] or bm['fallback_cases']:reasons.append(f'{cell}:scope_veto')
        if b['exact']!=b['cases']:reasons.append(f'{cell}:incomplete_novel_composition')
    retain=a['retention_A']
    if not retain['baseline_correct'] or retain['lost_correct'] or retain['eos_delta']<0 or retain['eventless_delta']>0:
        reasons.append('known_A_crossed:retention_veto')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)


def replay_selection(arm):
    seed=arm['seed'];name=arm['arm'];ids,_,base,groups=expanded_panel(seed)
    core=make_core(seed,ids);_,_,_,_,_,p=configure(core,ids,base,seed);install(core,p,'informative')
    graph=None;geometry=None;out=[]
    for old in arm['training']:
        stage=old['stage'];chosen,graph,geometry,r=select(core,input_options(groups[f'train{stage}',*FAMILIAR]),name,seed,stage,graph,geometry)
        if list(chosen)!=list(old['selected_case_ids']) or r['selected_sha256']!=old['selection']['selected_sha256'] or r['graph']['graph_sha256']!=old['selection']['graph']['graph_sha256']:
            raise ValueError('block selection replay mismatch')
        if name=='dispersed_doptimal' and r['geometry_gram_sha256']!=old['selection']['geometry_gram_sha256']:
            raise ValueError('dispersed geometry replay mismatch')
        out.append(dict(stage=stage,selected_sha256=r['selected_sha256'],graph_sha256=r['graph']['graph_sha256'],selector_physical_ticks=0))
    return out


def export_evidence(report,directory):
    expected=[(seed,arm) for seed in report['seeds'] for arm in report['arms']]
    if [(r['seed'],r['arm']) for r in report['results']]!=expected or len(set(expected))!=len(expected):raise ValueError('incomplete block panel')
    rows=[];results=[]
    contrasts=(('dispersed_doptimal','complete_random'),('complete_random','complete_graph'),
               ('dispersed_doptimal','complete_graph'),('dispersed_doptimal','hybrid_graph'),
               ('complete_graph','hybrid_graph'),('hybrid_graph','full'))
    for arm in report['results']:
        seed=arm['seed'];name=arm['arm'];_,_,_,groups=expanded_panel(seed);metrics={}
        for stage,entry in arm['reports'].items():
            packed={}
            for cell,r in entry.items():
                if cell in ('retention_A','paired_reserve'):packed[cell]=r;continue
                if cell=='known_A_crossed':cases=groups['seen1',*CROSSED]
                else:
                    p,m=cell.split(':');cases=groups['reserve',p,int(m)]
                if score_scope(cases,r)!=r['scope_metrics'] or closure_metrics(cases,r)!=r['closure']:raise ValueError('block aggregate mismatch')
                by={c.sequence.case_id:c for c in cases}
                for row in r['rows']:
                    c=by[row['case_id']]
                    rows.append(dict(seed=seed,arm=name,stage=stage,cell=cell,semantic_mode=c.mode,orientation=c.family%2,block=c.family//2,
                        case_id=row['case_id'],prompt=c.sequence.prompt,expected_ids=' '.join(map(str,row['expected_ids'])),
                        decision_ids=' '.join(map(str,row['decision_ids'])),observed_output=row['observed_output'],
                        completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],physical_ticks=row['physical_ticks'],
                        eventless_decisions=row['eventless_decisions']))
                packed[cell]={k:v for k,v in r.items() if k!='rows'}
            metrics[stage]=packed
        results.append({**{k:v for k,v in arm.items() if k!='reports'},'metrics':metrics,'selection_replay':replay_selection(arm)})
    paired=[]
    for seed in report['seeds']:
        arms={r['arm']:r for r in report['results'] if r['seed']==seed}
        _,_,_,groups=expanded_panel(seed)
        pairwise={f'{a}->{b}':{label(cell):compare_rows(groups['reserve',*cell],
            arms[a]['reports']['stage3'][label(cell)],arms[b]['reports']['stage3'][label(cell)]) for cell in (FAMILIAR,CROSSED)}
            for a,b in contrasts}
        paired.append(dict(seed=seed,paired=pairwise,gates={a:gate(arms,a) for a in ('complete_graph','hybrid_graph')}))
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results,'seed_metrics':paired},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[127,128,129])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        for arm in ARMS:
            r=run_arm(seed,arm);results.append(r)
            m=r['reports']['stage3'][label(CROSSED)]
            print(seed,arm,'joint reserve',m['exact'],'complete blocks',m['closure']['complete_blocks_exact'],flush=True)
            report=dict(schema='ziwago.research.contrast_blocks.v1',seeds=args.seeds,arms=list(ARMS),results=results,release_permitted=False)
            args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
