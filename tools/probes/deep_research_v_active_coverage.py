#!/usr/bin/env python3
"""Sample-efficient native directed coverage versus random/full comparators."""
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
from ziwago.research.scope_coverage import expanded_panel,matched_receipts
from ziwago.research.active_coverage import ARMS,input_options,select_inputs,capture_with_cost
from ziwago.research.native_continual import score_closed_loop,retention_compare,compute_projector_proposal
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256


def label(cell):return ':'.join(map(str,cell))


def evaluate(core,cases):
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    return {**r,'scope_metrics':score_scope(cases,r)}


def coverage_audit(cases):
    """Offline fixture audit; not used by the selector."""
    out={}
    for mode in ('note','scope'):
        selected=[c for c in cases if c.mode==mode]
        directed={c.operands if mode=='note' else (c.operands[0],c.payload) for c in selected}
        out[mode]=dict(cases=len(selected),effective_directed_pairs=len(directed),
                       operation_counts={op:sum(c.operation==op for c in selected) for op in ('copy','swap')})
    return out


@torch.no_grad()
def run_arm(seed,arm):
    start=time.monotonic();ids,offsets,base,groups=expanded_panel(seed)
    core=make_core(seed,ids);loop=core.spiking_language_loop
    boundary,bsha,discovery,dsha,families,policies=configure(core,ids,base,seed)
    install(core,policies,'informative')
    prior=None;ledger=None;all_captures=[];training=[];reports={}
    for stage in range(1,4):
        pool=groups[f'train{stage}',*FAMILIAR]
        before=data_sha256(core.export_runtime_state())
        selection=select_inputs(core,input_options(pool),arm=arm,seed=seed,stage=stage,prior=prior)
        prior=selection['gram']
        if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('selector changed owner')
        keep=set(selection['selected_ids']);cases=[c for c in pool if c.sequence.case_id in keep]
        observed=[];cost=[]
        for c in cases:
            r,ticks=capture_with_cost(core,c.sequence);observed.append(r);cost.append(ticks)
        matched_receipts(cases,observed,loop)
        all_captures.extend(observed)
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        clean=compute_projector_proposal(loop,all_captures)
        if not torch.equal(ledger['candidate'],clean['candidate']):
            raise RuntimeError('compact/clean readout differs on actual selected observations')
        loop.w_projector.copy_(ledger['candidate'])
        training.append(dict(stage=stage,selection=selection['report'],coverage=coverage_audit(cases),
            captures=len(observed),eventful=sum(len(x.features) for x in observed),
            eventless=sum(x.eventless_positions for x in observed),
            teacher_ticks=sum(t['teacher_ticks'] for t in cost),exploratory_ticks=sum(t['exploratory_ticks'] for t in cost),
            physical_acquisition_ticks=sum(t['physical_acquisition_ticks'] for t in cost),
            ledger_tensor_bytes=ledger['persistent_tensor_bytes'],clean_rebuild_bit_exact=True))
        if stage==1:
            reports['stage1']={'known_A_crossed':evaluate(core,groups['seen1',*CROSSED])}
        if stage==3:
            known=evaluate(core,groups['seen1',*CROSSED])
            a=evaluate(core,groups['reserve',*FAMILIAR]);b=evaluate(core,groups['reserve',*CROSSED])
            reports['stage3']={'known_A_crossed':known,
                'retention_A':retention_compare(reports['stage1']['known_A_crossed'],known),
                label(FAMILIAR):a,label(CROSSED):b,
                'paired_reserve':paired_variants(groups['reserve',*FAMILIAR],a,groups['reserve',*CROSSED],b)}
        print(seed,arm,'stage',stage,'captures',len(observed),'direction cells',selection['report']['orientation_cells'],
              'acquisition ticks',training[-1]['physical_acquisition_ticks'],flush=True)
    return dict(seed=seed,arm=arm,offsets=offsets,token_ids=ids,scope_policy_sha256=policies['informative'][1],
                training=training,reports=reports,elapsed_seconds=time.monotonic()-start,release_permitted=False)


def compare_rows(cases,old,new):
    a={r['case_id']:r for r in old['rows']};b={r['case_id']:r for r in new['rows']}
    if set(a)!=set(b) or set(a)!={c.sequence.case_id for c in cases}:raise ValueError('unmatched paired outcomes')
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


def gate(arms,candidate):
    reasons=[];a=arms[candidate]['reports']['stage3']
    for cell in (label(FAMILIAR),label(CROSSED)):
        b=a[cell];bm=b['scope_metrics']
        for control in ('sparse','random'):
            old=arms[control]['reports']['stage3'][cell]
            x={r['case_id']:r for r in old['rows']};y={r['case_id']:r for r in b['rows']}
            if set(x)!=set(y):raise ValueError('unmatched candidate/control reserve')
            if b['exact']<=old['exact']:reasons.append(f'{cell}/{control}:no_exact_improvement')
            if any(x[k]['completed_exact'] and not y[k]['completed_exact'] for k in x):
                reasons.append(f'{cell}/{control}:lost_correct_case')
            if bm['mode_pair_exact']<old['scope_metrics']['mode_pair_exact'] or b['learned_eos']<old['learned_eos'] or b['eventless']>old['eventless']:
                reasons.append(f'{cell}/{control}:contrast_or_eos_regression')
        if bm['protected_false_deletions'] or bm['fallback_cases']:reasons.append(f'{cell}:scope_veto')
        if b['exact']!=b['cases']:reasons.append(f'{cell}:incomplete_novel_composition')
    retain=a['retention_A']
    if not retain['baseline_correct'] or retain['lost_correct'] or retain['eos_delta']<0 or retain['eventless_delta']>0:
        reasons.append('known_A_crossed:retention_veto')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)


def replay_selections(arm_result):
    """Reconstruct exact target-free inventory and check every prior digest.

    No native physical captures or free rollouts. VSA/semantic profile is
    fixed across detached projector teaching; replay must reproduce the
    selected IDs and geometry Gram SHA exactly before exporting them.
    """
    seed=arm_result['seed'];arm=arm_result['arm']
    ids,_,base,groups=expanded_panel(seed);core=make_core(seed,ids)
    _,_,_,_,_,policies=configure(core,ids,base,seed);install(core,policies,'informative')
    prior=None;replayed=[]
    for old in arm_result['training']:
        stage=old['stage'];options=input_options(groups[f'train{stage}',*FAMILIAR])
        r=select_inputs(core,options,arm=arm,seed=seed,stage=stage,prior=prior);prior=r['gram']
        receipts=r['report']
        for field in ('selected_sha256','geometry_gram_sha256','selected_count','orientation_cells'):
            if receipts[field]!=old['selection'][field]:raise ValueError(f'nonreproducible selection {seed}/{arm}/{stage}/{field}')
        replayed.append(dict(stage=stage,selected_case_ids=r['selected_ids'],
             candidate_inventory_sha256=data_sha256(tuple((o.case_id,o.prompt,o.block,o.mode,o.operation,o.orientation) for o in options)),
             selected_sha256=receipts['selected_sha256'],geometry_gram_sha256=receipts['geometry_gram_sha256'],
             selector_physical_ticks=receipts['selector_physical_ticks']))
    return replayed


def export_evidence(report,directory):
    expected=[(seed,arm) for seed in report['seeds'] for arm in report['arms']]
    if [(r['seed'],r['arm']) for r in report['results']]!=expected or len(set(expected))!=len(expected):
        raise ValueError('incomplete active coverage panel')
    rows=[];results=[]
    contrasts=(('sparse','random'),('sparse','structured'),('random','structured'),('structured','doptimal'),
               ('random','doptimal'),('structured','full'),('doptimal','full'))
    seed_metrics=[]
    for arm in report['results']:
        seed=arm['seed'];name=arm['arm'];_,_,_,groups=expanded_panel(seed);metrics={}
        for stage,entry in arm['reports'].items():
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
            metrics[stage]=packed
        results.append({**{k:v for k,v in arm.items() if k!='reports'},'metrics':metrics,
                        'selection_replay':replay_selections(arm)})
    for seed in report['seeds']:
        arms={r['arm']:r for r in report['results'] if r['seed']==seed}
        _,_,_,groups=expanded_panel(seed)
        pairwise={f'{a}->{b}':{label(cell):compare_rows(groups['reserve',*cell],
                arms[a]['reports']['stage3'][label(cell)],arms[b]['reports']['stage3'][label(cell)]) for cell in (FAMILIAR,CROSSED)}
                for a,b in contrasts}
        seed_metrics.append(dict(seed=seed,paired=pairwise,gates={a:gate(arms,a) for a in ('structured','doptimal')}))
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results,'seed_metrics':seed_metrics},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[117,118,119])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        for arm in ARMS:
            r=run_arm(seed,arm);results.append(r)
            m=r['reports']['stage3'][label(CROSSED)]['scope_metrics']
            print(seed,arm,'joint reserve',[(k,v['exact'],v['cases']) for k,v in m['by_mode'].items()],flush=True)
            report=dict(schema='ziwago.research.active_coverage.v1',seeds=args.seeds,arms=list(ARMS),results=results,release_permitted=False)
            args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
