#!/usr/bin/env python3
"""Native dual-role boundary scaffold, matched raw control and causal nulls."""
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
from tools.probes.deep_research_v_sensory import make_sensory_core
from ziwago.research.dual_role_inventory import panel,MARKERS,dual_contrasts,paired_variants
from ziwago.research.role_boundary import fit_boundary_scaffold
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256

MODES=('role_unit','role_marker')
FAMILIAR=('suffix',0)
CROSSED=('before',1)
RESERVE=(('suffix',0),('suffix',1),('before',0),('before',1),('between',1),('before',2))


def make_core(seed,token_ids):
    return make_sensory_core(seed,token_ids)


def configure(core,token_ids,groups):
    # Explicit known alphabet (including untrained B marker pair); unknown
    # pair C is NOT supplied. This is a boundary oracle, not parser learning.
    alphabet=tuple(tuple(token_ids[t] for t in p) for p in MARKERS[:2])
    before=data_sha256(core.export_runtime_state())
    profile,sha=fit_boundary_scaffold(core,[c.sequence.prompt for c in groups['train1',*FAMILIAR]],alphabet)
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('boundary calibration mutated owner')
    core.research_boundary_profile=profile;core.research_boundary_profile_sha256=sha
    return profile,sha


def evaluate(core,groups,name,cell,mode):
    cases=groups[name,*cell]
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=mode)
    return {**r,'contrasts':dual_contrasts(cases,r)}


def label(cell):return f'{cell[0]}:{cell[1]}'


@torch.no_grad()
def run_arm(seed,mode):
    start=time.monotonic();token_ids,offsets,groups=panel(seed)
    core=make_core(seed,token_ids);loop=core.spiking_language_loop
    profile,sha=configure(core,token_ids,groups)
    ledger=None;training=[];reports={};initial={}
    def group_eval(name,cells):
        out={label(cell):evaluate(core,groups,name,cell,mode) for cell in cells}
        pairs={label(c):paired_variants(groups[name,*FAMILIAR],out[label(FAMILIAR)],groups[name,*c],out[label(c)])
               for c in cells if c!=FAMILIAR}
        return dict(cells=out,paired=pairs)
    for stage in range(1,4):
        cases=groups[f'train{stage}',*FAMILIAR]
        observed=[capture_training_sequence(core,c.sequence,query_preparation_mode=mode) for c in cases]
        # All directed semantic pairs per offset are distinct. A collapse in
        # actual prefill is a failure, never masked by artificial receipts.
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        loop.w_projector.copy_(ledger['candidate'])
        names=[f'seen{stage}'] if stage<3 else ['seen1','seen2','seen3']
        out={g:group_eval(g,(FAMILIAR,CROSSED)) for g in names}
        initial[f'seen{stage}']=out[f'seen{stage}']
        retain={}
        if stage==3:
            out['development']=group_eval('development',(FAMILIAR,))
            out['reserve']=group_eval('reserve',RESERVE)
            retain={g:{label(c):retention_compare(initial[g]['cells'][label(c)],out[g]['cells'][label(c)])
                      for c in (FAMILIAR,CROSSED)} for g in ('seen1','seen2')}
        reports[f'stage{stage}']=dict(groups=out,retention=retain)
        training.append(dict(stage=stage,captures=len(observed),eventful=sum(len(x.features) for x in observed),
             eventless=sum(x.eventless_positions for x in observed),physical_ticks=sum(x.physical_ticks for x in observed),
             ledger_tensor_bytes=ledger['persistent_tensor_bytes']))
        print(seed,mode,'stage',stage,'captures',len(observed),flush=True)
    # Fixed-site and lexical deletion are causal inference-only nulls on
    # the exact trained dynamic W, not separately trained systems.
    controls={}
    if mode=='role_marker':
        for control in ('role_fixed','role_blacklist'):
            controls[control]={label(c):evaluate(core,groups,'reserve',c,control) for c in (FAMILIAR,CROSSED)}
    return dict(seed=seed,mode=mode,offsets=offsets,token_ids=token_ids,profile=profile,profile_sha256=sha,
                training=training,reports=reports,controls=controls,elapsed_seconds=time.monotonic()-start,
                release_permitted=False)


def component_gate(unit,marker):
    reasons=[]
    a=unit['reports']['stage3']['groups']['reserve']['cells'];b=marker['reports']['stage3']['groups']['reserve']['cells']
    for cell in (label(v) for v in RESERVE[:-1]):
        ra,rb=a[cell],b[cell]
        old={r['case_id']:r for r in ra['rows']};new={r['case_id']:r for r in rb['rows']}
        if set(old)!=set(new):raise ValueError('unmatched reserve receipts')
        if any(old[k]['completed_exact'] and not new[k]['completed_exact'] for k in old):
            reasons.append(f'{cell}:lost_unit_correct')
        for key in ('exact','learned_eos'):
            if rb[key]<ra[key]:reasons.append(f'{cell}:{key}_regression')
        if rb['eventless']>ra['eventless']:reasons.append(f'{cell}:eventless_regression')
        if rb['contrasts']['fallback_cases']:reasons.append(f'{cell}:unexpected_fallback')
        for key in ('dual_role_exact','operation_pair_exact','quadruple_exact'):
            if rb['contrasts'][key]<ra['contrasts'][key]:reasons.append(f'{cell}:{key}_regression')
    if b[label(CROSSED)]['exact']<=a[label(CROSSED)]['exact']:reasons.append('no_joint_novelty_gain')
    for g,rs in marker['reports']['stage3']['retention'].items():
        for cell,r in rs.items():
            if not r['baseline_correct'] or r['lost_correct'] or r['eventless_delta']>0 or r['eos_delta']<0:
                reasons.append(f'{g}/{cell}:retention_veto')
    for stage,names in (('stage1',('seen1',)),('stage2',('seen2',)),('stage3',('seen1','seen2','seen3'))):
        ua=unit['reports'][stage]['groups'];mb=marker['reports'][stage]['groups']
        for name in names:
            for cell in (label(FAMILIAR),label(CROSSED)):
                old={r['case_id']:r for r in ua[name]['cells'][cell]['rows']}
                new={r['case_id']:r for r in mb[name]['cells'][cell]['rows']}
                if set(old)!=set(new):raise ValueError('unmatched old role cases')
                if any(old[k]['completed_exact'] and not new[k]['completed_exact'] for k in old):
                    reasons.append(f'{stage}/{name}/{cell}:old_unit_competence_loss')
    supported_pass=not reasons
    # Unknown marker identity is an unsupported boundary: separate explicit
    # fallback, cannot count as broad role competence.
    if b['before:2']['contrasts']['fallback_cases']:
        reasons.append('unknown_marker_identity:unsupported_alignment')
    return dict(component_candidate_pass=not reasons,supported_scaffold_pass=supported_pass,veto_reasons=reasons,release_permitted=False)


def export_evidence(report,directory):
    expected=[(s,m) for s in report['seeds'] for m in report['modes']]
    if [(r['seed'],r['mode']) for r in report['results']]!=expected or len(set(expected))!=len(expected):
        raise ValueError('incomplete role report')
    rows=[];results=[]
    for arm in report['results']:
        seed=arm['seed'];mode=arm['mode'];_,_,groups=panel(seed)
        def pack(stage,name,cell,r,actual_mode):
            p,m=cell.split(':');cases=groups[name,p,int(m)]
            contrasts=dual_contrasts(cases,r)
            if any(contrasts.get(k)!=v for k,v in r['contrasts'].items()):raise ValueError('invalid role contrast aggregates')
            by={c.sequence.case_id:c for c in cases}
            for row in r['rows']:
                c=by[row['case_id']];receipt=row['research_role_boundary']
                rows.append(dict(seed=seed,mode=mode,actual_mode=actual_mode,stage=stage,group=name,cell=cell,
                      case_id=row['case_id'],prompt=c.sequence.prompt,expected_ids=' '.join(map(str,row['expected_ids'])),
                      decision_ids=' '.join(map(str,row['decision_ids'])),observed_output=row['observed_output'],
                      completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                      physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions'],
                      chosen_pole_sha256=receipt['chosen_pole_sha256'],kept_positions=' '.join(map(str,receipt['kept_positions'])),
                      fallback_reason=receipt['fallback_reason'] or ''))
            return {**{k:v for k,v in r.items() if k not in ('rows','contrasts')},'contrasts':contrasts}
        metrics={}
        for stage,entry in arm['reports'].items():
            metrics[stage]=dict(retention=entry['retention'],groups={name:dict(paired=g['paired'],
                cells={cell:pack(stage,name,cell,r,mode) for cell,r in g['cells'].items()}) for name,g in entry['groups'].items()})
        controls={control:{cell:pack('after_C','reserve',cell,r,control) for cell,r in cs.items()}
                  for control,cs in arm['controls'].items()}
        results.append({**{k:v for k,v in arm.items() if k not in ('reports','controls')},'metrics':metrics,'controls':controls})
    gates=[]
    for seed in report['seeds']:
        a,b=[r for r in report['results'] if r['seed']==seed]
        gates.append(dict(seed=seed,**component_gate(a,b)))
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results,'gates':gates},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[77,78,79])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        for mode in MODES:
            r=run_arm(seed,mode);results.append(r)
            res=r['reports']['stage3']['groups']['reserve']['cells']
            print(seed,mode,'reserve',[(k,v['exact'],v['contrasts']['dual_role_exact']) for k,v in res.items()],flush=True)
            report=dict(schema='ziwago.research.dual_role.v1',seeds=args.seeds,modes=list(MODES),results=results,release_permitted=False)
            args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
