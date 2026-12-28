#!/usr/bin/env python3
"""V.15: equal actual physical acquisition budget, full vs prefix teaching."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_scope import make_core,configure,install
from ziwago.research.scope_coverage import expanded_panel
from ziwago.research.scope_inventory import FAMILIAR,CROSSED,score_scope
from ziwago.research.active_coverage import input_options
from ziwago.research.position_budget import PLANS,allocate,acquire
from ziwago.research.native_continual import score_closed_loop,compute_projector_proposal,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.contrast_blocks import closure_metrics
from ziwago.organism.trainer_handoff import data_sha256


def evaluate(core,cases):
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='scope_gate')
    return {**r,'scope_metrics':score_scope(cases,r),'closure':closure_metrics(cases,r)}


@torch.no_grad()
def run_arm(seed,arm):
    start=time.monotonic(); ids,offsets,base,groups=expanded_panel(seed); core=make_core(seed,ids); loop=core.spiking_language_loop
    _,_,_,_,_,policies=configure(core,ids,base,seed);install(core,policies,'informative')
    training=[];records=[];reports={};ledger=None;all_receipts=[]
    for stage in range(1,4):
        pool=groups[f'train{stage}',*FAMILIAR]; options=input_options(pool)
        plan,selection=allocate(options,arm=arm,seed=seed,stage=stage);by={c.sequence.case_id:c for c in pool}
        if plan != allocate(options,arm=arm,seed=seed,stage=stage)[0]:raise RuntimeError('selector replay mismatch')
        before=data_sha256(core.export_runtime_state()); observed=[];cost=0; positions=0; omitted=0
        for key,n in plan:
            c=by[key];r,receipt=acquire(core,c.sequence,n,legacy=PLANS[arm][2]);observed.append(r)
            cost+=receipt['cost']['physical_acquisition_ticks'];positions+=r.observed_positions;omitted+=len(receipt['omitted_positions'])
            records.append(dict(seed=seed,arm=arm,stage=stage,case_id=key,expected_positions=n,observed_positions=r.observed_positions,
                                eventless_positions=r.eventless_positions,prompt=c.sequence.prompt,target_ids=list(c.sequence.target_ids),
                                observed_target_ids=r.targets.tolist(),prefill_sha256=r.prefill_sha256,**receipt))
        if data_sha256(core.export_runtime_state())!=before or cost!=selection['planned_ticks'] or len(observed)!=selection['cases']:
            raise RuntimeError('owner or physical budget mismatch')
        all_receipts.extend(observed)
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        clean=compute_projector_proposal(loop, all_receipts)
        if data_sha256(ledger['candidate'])!=data_sha256(clean['candidate']):raise RuntimeError('compact rebuild differs from clean receipt inventory')
        loop.w_projector.copy_(ledger['candidate'])
        training.append(dict(stage=stage,selection=selection,plan=list(plan),physical_ticks=cost,observed_positions=positions,omitted_positions=omitted,
                             eventless_positions=sum(r.eventless_positions for r in observed),clean_rebuild_bit_exact=True,weights_sha256=data_sha256(loop.w_projector)))
        print(seed,arm,stage,'ticks',cost,'cases',len(observed),'positions',positions,'omitted',omitted,flush=True)
        if stage==1:reports['stage1']={'known_A_crossed':evaluate(core,groups['seen1',*CROSSED])}
        if stage==3:
            reports['stage3']={name:evaluate(core,cases) for name,cases in (
                ('known_A_crossed',groups['seen1',*CROSSED]),('novel_familiar',groups['reserve',*FAMILIAR]),('novel_crossed',groups['reserve',*CROSSED]))}
    retention=retention_compare(reports['stage1']['known_A_crossed'],reports['stage3']['known_A_crossed'])
    return dict(seed=seed,arm=arm,offsets=offsets,training=training,acquisitions=records,reports=reports,retention_A=retention,
                elapsed_seconds=round(time.monotonic()-start,3),release_permitted=False)


def paired(a,b):
    x={r['case_id']:r for r in a['rows']};y={r['case_id']:r for r in b['rows']}
    if set(x)!=set(y) or any(x[k]['expected_ids']!=y[k]['expected_ids'] for k in x):raise RuntimeError('unmatched free reserve')
    return dict(gained=sum(not x[k]['completed_exact'] and y[k]['completed_exact'] for k in x),
                lost=sum(x[k]['completed_exact'] and not y[k]['completed_exact'] for k in x),
                exact_a=a['exact'],exact_b=b['exact'],same_outputs=sum(x[k]['decision_ids']==y[k]['decision_ids'] for k in x),
                count=len(x))


def contrasts(results):
    seals=[]
    for seed in sorted({r['seed'] for r in results}):
        arms={r['arm']:r for r in results if r['seed']==seed}
        if set(arms)!=set(PLANS):raise RuntimeError('incomplete panel')
        comparisons={};gates={}
        for name in ('reuse56','balanced74','broad86'):
            reasons=[]
            for ctrl in ('legacy44',) if name=='reuse56' else ('legacy44','reuse56'):
                for group in ('novel_familiar','novel_crossed'):
                    a=arms[ctrl]['reports']['stage3'][group];b=arms[name]['reports']['stage3'][group]
                    p=paired(a,b);comparisons[f'{ctrl}->{name}:{group}']=p
                    if p['exact_b']<=p['exact_a'] or p['lost']:reasons.append(f'{ctrl}/{group}:no_strict_gain_or_lost_correct')
                    if b['learned_eos']<a['learned_eos'] or b['eventless']>a['eventless']:reasons.append(f'{ctrl}/{group}:event_or_EOS_regression')
                    if b['exact']!=b['cases']:reasons.append(f'{group}:incomplete_novel_composition')
                    if b['scope_metrics']['protected_false_deletions'] or b['scope_metrics']['fallback_cases']:reasons.append(f'{group}:scope_veto')
            r=arms[name]['retention_A']
            if not r['baseline_correct'] or r['lost_correct'] or r['eos_delta']<0 or r['eventless_delta']>0:reasons.append('retention_veto')
            gates[name]=dict(component_candidate_pass=not reasons,veto_reasons=sorted(set(reasons)),release_permitted=False)
        seals.append(dict(seed=seed,comparisons=comparisons,gates=gates))
    return seals


def export(report,directory):
    directory.mkdir(parents=True,exist_ok=True);rows=[];results=[]
    with (directory/'acquisitions.jsonl').open('w',encoding='utf-8') as f:
        for arm in report['results']:
            for r in arm['acquisitions']:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            metrics={}
            for stage,groups in arm['reports'].items():
                metrics[stage]={}
                for group,metrics_report in groups.items():
                    for row in metrics_report['rows']:
                        rows.append(dict(seed=arm['seed'],arm=arm['arm'],stage=stage,group=group,case_id=row['case_id'],
                            family_id=row['family_id'],expected_ids=' '.join(map(str,row['expected_ids'])),decision_ids=' '.join(map(str,row['decision_ids'])),
                            observed_output=row['observed_output'],completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                            physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions']))
                    metrics[stage][group]={k:v for k,v in metrics_report.items() if k!='rows'}
            results.append({**{k:v for k,v in arm.items() if k not in ('acquisitions','reports')},'metrics':metrics})
    return rows,results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[163,167,173]);p.add_argument('--output',type=Path,required=True);p.add_argument('--evidence-dir',type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in a.seeds:
        for arm in PLANS:
            results.append(run_arm(seed,arm));r=results[-1];print(seed,arm,'reserve',r['reports']['stage3']['novel_crossed']['exact'],flush=True)
            a.output.write_text(json.dumps(dict(schema='ziwago.research.position_budget.v1',seeds=a.seeds,results=results,release_permitted=False),allow_nan=False)+'\n')
    envelope=dict(schema='ziwago.research.position_budget.v1',seeds=a.seeds,arms=list(PLANS),results=results,comparisons=contrasts(results),release_permitted=False)
    rows,summary=export(envelope,a.evidence_dir)
    with (a.evidence_dir/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (a.evidence_dir/'summary.json').write_text(json.dumps({**envelope,'results':summary},indent=2,allow_nan=False)+'\n')
    return 0
if __name__=='__main__':raise SystemExit(main())
