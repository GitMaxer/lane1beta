#!/usr/bin/env python3
"""Fresh, crossed context/novel-pair native diagnostics and consistency ridge."""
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
from tools.probes.deep_research_v_native_continual import make_core
from ziwago.research.context_inventory import panel,matched,compare_wrappers,context_component_gate
from ziwago.research.compositional import score_contrasts
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.wrapper_consistency import propose_context_ridge

MODES=('single_wrapper','multi_wrapper','context_ridge')
QUERY_MODE='angle_control'
STRENGTH=1.0


def make_context_core(seed,token_ids):
    core=make_core(seed)
    core._id_to_token_raw={i:('' if i==0 else ' ')+w for w,i in token_ids.items()}
    core.encode_text=lambda text:[token_ids[w.strip().lower()] for w in text.split()]
    return core


@torch.no_grad()
def run_seed(seed):
    start=time.monotonic();token_ids,offsets,groups=panel(seed)
    core=make_context_core(seed,token_ids);loop=core.spiking_language_loop
    ledger={};all_pairs=[];reports={m:{} for m in MODES};training=[]
    initial={m:{} for m in MODES}
    def evaluate(group):
        variants={}
        for w in (0,2):
            cases=groups[group,w]
            r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=QUERY_MODE)
            variants[str(w)]={**r,'contrasts':score_contrasts(cases,r)}
        return dict(variants=variants,paired=compare_wrappers(groups[group,0],variants['0'],groups[group,2],variants['2']))
    def advance(mode,observed):
        old=ledger.get(mode)
        out=advance_compact_projector(loop,observed,**({} if old is None else
                     dict(prior=old['state'],expected_prior_sha256=old['state_sha256'])))
        ledger[mode]=out
        return out
    for stage in range(1,4):
        # Capture both wrapper variants at the same ordinary-multi owner.
        # All arms get the same observations; single uses only tag0 by design.
        name=f'train{stage}';ca=groups[name,0];cb=groups[name,1]
        a=[capture_training_sequence(core,c.sequence,query_preparation_mode=QUERY_MODE) for c in ca]
        b=[capture_training_sequence(core,c.sequence,query_preparation_mode=QUERY_MODE) for c in cb]
        by={r.case_id:r for r in a+b}
        all_pairs.extend((c,by[c.sequence.case_id],d,by[d.sequence.case_id]) for c,d in matched(ca,cb))
        single=advance('single_wrapper',a);multi=advance('multi_wrapper',a+b)
        ridge=propose_context_ridge(loop,multi['state'],expected_sha256=multi['state_sha256'],pairs=all_pairs,strength=STRENGTH)
        zero=propose_context_ridge(loop,multi['state'],expected_sha256=multi['state_sha256'],pairs=all_pairs,strength=0)
        if not torch.allclose(zero['candidate'],multi['candidate'],rtol=1e-6,atol=1e-7):
            raise RuntimeError('zero consistency did not match ordinary compact solution')
        candidates={'single_wrapper':single['candidate'],'multi_wrapper':multi['candidate'],'context_ridge':ridge['candidate']}
        ds=[float((x.features[0]-y.features[0]).norm()) for x,y in zip(a,b) if not x.eventless_positions and not y.eventless_positions]
        training.append(dict(stage=stage,captures=len(a+b),single_captures=len(a),
            eventful=sum(len(x.features) for x in a+b),eventless=sum(x.eventless_positions for x in a+b),
            physical_ticks=sum(x.physical_ticks for x in a+b),
            first_feature_wrapper_pairs=len(ds),first_feature_wrapper_mean_l2=sum(ds)/len(ds) if ds else None,
            zero_max_weight_error=float((zero['candidate']-multi['candidate']).abs().max()),
            compact_tensor_bytes=multi['persistent_tensor_bytes'],ridge={k:v for k,v in ridge.items() if k!='candidate'}))
        for mode,w in candidates.items():
            loop.w_projector.copy_(w)
            # Known tag0 is intentionally an in-sample diagnostic, not holdout.
            names=[f'seen{stage}'] if stage<3 else ['seen1','seen2','seen3']
            if stage==1:names+=['development'] # untrained pair x wrapper baseline
            if stage==3:names+=['development','reserve'] # reserve is opened once
            out={g:evaluate(g) for g in names}
            initial[mode][f'seen{stage}']=out[f'seen{stage}']
            retention={}
            if stage==3:
                for g in ('seen1','seen2'):
                    retention[g]={k:retention_compare(initial[mode][g]['variants'][k],out[g]['variants'][k]) for k in ('0','2')}
            reports[mode][f'stage{stage}']=dict(groups=out,retention=retention)
        loop.w_projector.copy_(multi['candidate'])
        print(f'seed {seed} stage {stage}: capture {len(a+b)}, complete contrast rows {ridge["contrast_rows"]}, '
              f'gap {ridge["ordinary_mean_logit_gap_sq"]:.4g}->{ridge["candidate_mean_logit_gap_sq"]:.4g}',flush=True)
    return dict(seed=seed,offsets=offsets,token_ids=token_ids,training=training,reports=reports,
                elapsed_seconds=time.monotonic()-start,component_gate=context_component_gate(reports['multi_wrapper'],reports['context_ridge']),release_permitted=False)


def export_evidence(report,directory):
    if report.get('schema')!='ziwago.research.context.v1' or [r['seed'] for r in report['results']]!=report['seeds']:
        raise ValueError('incomplete panel report')
    rows=[];summary=[]
    for arm in report['results']:
        seed=arm['seed'];_,_,inv=panel(seed);metrics={}
        for mode,stages in arm['reports'].items():
            metrics[mode]={}
            for stage,data in stages.items():
                group_metrics={}
                for name,group in data['groups'].items():
                    paired=compare_wrappers(inv[name,0],group['variants']['0'],inv[name,2],group['variants']['2'])
                    if paired!=group['paired']:raise ValueError('wrapper aggregate differs from verified native rows')
                    group_metrics[name]=dict(paired=paired,variants={})
                    for wrapper,r in group['variants'].items():
                        contrasts=score_contrasts(inv[name,int(wrapper)],r)
                        if contrasts!=r['contrasts']:raise ValueError('contrast aggregate mismatch')
                        group_metrics[name]['variants'][wrapper]={k:v for k,v in r.items() if k!='rows'}
                        cases={c.sequence.case_id:c for c in inv[name,int(wrapper)]}
                        for row in r['rows']:
                            case=cases[row['case_id']]
                            rows.append(dict(seed=seed,mode=mode,stage=stage,group=name,wrapper=wrapper,
                                case_id=row['case_id'],prompt=case.sequence.prompt,expected_ids=' '.join(map(str,row['expected_ids'])),
                                decision_ids=' '.join(map(str,row['decision_ids'])),observed_output=row['observed_output'],
                                completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                                physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions']))
                metrics[mode][stage]=dict(groups=group_metrics,retention=data['retention'])
        summary.append({**{k:v for k,v in arm.items() if k!='reports'},'metrics':metrics,
                        'component_gate':context_component_gate(arm['reports']['multi_wrapper'],arm['reports']['context_ridge'])})
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':summary},allow_nan=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[57,58,59])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        r=run_seed(seed);results.append(r)
        report=dict(schema='ziwago.research.context.v1',seeds=args.seeds,modes=list(MODES),query_mode=QUERY_MODE,
                    strength=STRENGTH,results=results,release_permitted=False)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        for mode in MODES:
            print(seed,mode,[(g,[r['exact'] for r in x['variants'].values()]) for g,x in r['reports'][mode]['stage3']['groups'].items()],flush=True)
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
