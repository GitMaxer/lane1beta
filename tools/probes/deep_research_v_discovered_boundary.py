#!/usr/bin/env python3
"""Learn boundary IDs from paired prompts, then add a new identity at fixed W."""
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
from ziwago.research.discovered_role_inventory import panel,FAMILIAR,JOINT,SUPPORTED,NEW,CALIBRATION
from ziwago.research.dual_role_inventory import matched,dual_contrasts,paired_variants,MARKERS
from ziwago.research.boundary_discovery import discover_boundaries,fit_discovered_scaffold,extend_discovered_scaffold
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.shared_probe import projector_binding
from ziwago.organism.trainer_handoff import data_sha256


def label(cell):return ':'.join(map(str,cell))


def eval_cell(core,groups,name,cell):
    cases=groups[name,*cell]
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode='role_marker')
    return {**r,'contrasts':dual_contrasts(cases,r)}


def group_eval(core,groups,name,cells):
    out={label(cell):eval_cell(core,groups,name,cell) for cell in cells}
    pairs={label(c):paired_variants(groups[name,*FAMILIAR],out[label(FAMILIAR)],groups[name,*c],out[label(c)])
           for c in cells if c!=FAMILIAR and FAMILIAR in cells}
    return dict(cells=out,paired=pairs)


def compare_unchanged(a,b):
    if len(a['rows'])!=len(b['rows']):raise ValueError('unmatched baseline')
    old={r['case_id']:r for r in a['rows']};new={r['case_id']:r for r in b['rows']}
    if set(old)!=set(new):raise ValueError('unmatched preservation rows')
    return dict(cases=len(old),
        same_outputs=sum(tuple(old[k]['decision_ids'])==tuple(new[k]['decision_ids']) for k in old),
        same_chosen_pole=sum(old[k]['research_role_boundary']['chosen_pole_sha256']==new[k]['research_role_boundary']['chosen_pole_sha256'] for k in old),
        retained_exact=sum(old[k]['completed_exact'] and new[k]['completed_exact'] for k in old),
        baseline_exact=sum(r['completed_exact'] for r in old.values()))


def component_gate(reports,post,preservation,initial_marker_exact,new_marker_exact):
    old=reports['stage3']['groups'];reasons=[]
    for group,items in preservation.items():
        for cell,r in items.items():
            if r['same_outputs']!=r['cases'] or r['same_chosen_pole']!=r['cases'] or r['retained_exact']!=r['baseline_exact']:
                reasons.append(f'{group}/{cell}:previous_route_changed')
    for group,items in reports['stage3']['retention'].items():
        for cell,r in items.items():
            if not r['baseline_correct'] or r['lost_correct'] or r['eos_delta']<0 or r['eventless_delta']>0:
                reasons.append(f'{group}/{cell}:longitudinal_retention_veto')
    familiar=post['reserve']['cells'][label(FAMILIAR)]
    for cell in NEW:
        key=label(cell);x=old['reserve']['cells'][key];y=post['reserve']['cells'][key]
        pair=post['reserve']['paired'][key]
        if y['contrasts']['fallback_cases'] or y['exact']<=x['exact']:
            reasons.append(f'{key}:no_supported_new_marker_gain')
        if pair['same_chosen_pole']!=pair['cases'] or pair['equal_outputs']!=pair['cases']:
            reasons.append(f'{key}:noninvariant_supported_route')
        for metric in ('dual_role_exact','operation_pair_exact','quadruple_exact'):
            if y['contrasts'][metric]<familiar['contrasts'][metric]:
                reasons.append(f'{key}:{metric}_regression')
        if y['eventless']>x['eventless'] or y['learned_eos']<familiar['learned_eos']:
            reasons.append(f'{key}:event_or_eos_regression')
        if y['exact']!=y['cases']:reasons.append(f'{key}:incomplete_novel_composition')
    if not initial_marker_exact or not new_marker_exact:reasons.append('fixture_boundary_identity_mismatch')
    return dict(component_candidate_pass=not reasons,veto_reasons=reasons,release_permitted=False)


@torch.no_grad()
def run_seed(seed):
    start=time.monotonic();ids,offsets,groups=panel(seed);core=make_core(seed,ids);loop=core.spiking_language_loop
    a=groups['train1',*FAMILIAR];b=groups['fit_B',*JOINT]
    anchors=tuple(c.sequence.prompt for c in a)
    paired=tuple((x.sequence.prompt,y.sequence.prompt) for x,y in matched(a,b))
    before=data_sha256(core.export_runtime_state())
    discovered,disc_sha=discover_boundaries(core,paired)
    profile,sha=fit_discovered_scaffold(core,anchors,discovered,expected_discovery_sha256=disc_sha)
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('input discovery changed owner')
    core.research_boundary_profile=profile;core.research_boundary_profile_sha256=sha
    # Purely offline fixture identity check AFTER learning; never passed
    # to discovery, scaffold or native generation.
    expected_initial={tuple(ids[t] for t in p) for p in MARKERS[:2]}
    initial_marker_exact=set(discovered['marker_pairs'])==expected_initial
    ledger=None;initial={};training=[];reports={}
    for stage in range(1,4):
        cases=groups[f'train{stage}',*FAMILIAR]
        observed=[capture_training_sequence(core,c.sequence,query_preparation_mode='role_marker') for c in cases]
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        loop.w_projector.copy_(ledger['candidate'])
        names=[f'seen{stage}'] if stage<3 else ['seen1','seen2','seen3']
        out={g:group_eval(core,groups,g,(FAMILIAR,JOINT)) for g in names}
        initial[f'seen{stage}']=out[f'seen{stage}']
        retain={}
        if stage==3:
            out['reserve']=group_eval(core,groups,'reserve',SUPPORTED+NEW)
            retain={g:{label(c):retention_compare(initial[g]['cells'][label(c)],out[g]['cells'][label(c)])
                      for c in (FAMILIAR,JOINT)} for g in ('seen1','seen2')}
        reports[f'stage{stage}']=dict(groups=out,retention=retain)
        training.append(dict(stage=stage,captures=len(observed),eventful=sum(len(x.features) for x in observed),
             eventless=sum(x.eventless_positions for x in observed),physical_ticks=sum(x.physical_ticks for x in observed),
             ledger_tensor_bytes=ledger['persistent_tensor_bytes']))
        print(seed,'stage',stage,'captures',len(observed),flush=True)
    # Recalibrate a genuinely new marker using FOUR input pairs chosen before
    # observing results: one COPY variant0 prompt from each of four dev families.
    # No reserve pair or output label is supplied to calibration.
    ca=groups['calibrate_C',*FAMILIAR][::4];cb=groups['calibrate_C',*CALIBRATION][::4]
    new_pairs=tuple((x.sequence.prompt,y.sequence.prompt) for x,y in matched(ca,cb))
    if len(new_pairs)!=4:raise RuntimeError('unexpected fixed calibration budget')
    pre_state=data_sha256(core.export_runtime_state());w_sha=projector_binding(loop)
    new,new_sha=discover_boundaries(core,new_pairs,min_support=4)
    expanded,expanded_sha,extension=extend_discovered_scaffold(core,anchors,profile,expected_prior_sha256=sha,
        prior_discovery=discovered,expected_prior_discovery_sha256=disc_sha,new_discovery=new,expected_new_discovery_sha256=new_sha)
    if data_sha256(core.export_runtime_state())!=pre_state:raise RuntimeError('extension calibration changed owner')
    expected_expanded={tuple(ids[t] for t in p) for p in MARKERS}
    new_marker_exact=set(expanded['marker_pairs'])==expected_expanded
    core.research_boundary_profile=expanded;core.research_boundary_profile_sha256=expanded_sha
    # Demonstrate profile replacement is the only owner-state delta.
    expanded_state=data_sha256(core.export_runtime_state())
    core.research_boundary_profile=profile;core.research_boundary_profile_sha256=sha
    if data_sha256(core.export_runtime_state())!=pre_state:raise RuntimeError('old profile restore mismatch')
    core.research_boundary_profile=expanded;core.research_boundary_profile_sha256=expanded_sha
    if data_sha256(core.export_runtime_state())!=expanded_state or projector_binding(loop)!=w_sha:
        raise RuntimeError('extension changed projector or non-profile state')
    post={'reserve':group_eval(core,groups,'reserve',SUPPORTED+NEW)}
    post.update({g:group_eval(core,groups,g,(JOINT,)) for g in ('seen1','seen2','seen3')})
    old=reports['stage3']['groups']
    preservation={}
    for name in post:
        cells=SUPPORTED if name=='reserve' else (JOINT,)
        preservation[name]={label(c):compare_unchanged(old[name]['cells'][label(c)],post[name]['cells'][label(c)]) for c in cells}
    if projector_binding(loop)!=w_sha or data_sha256(core.export_runtime_state())!=expanded_state:
        raise RuntimeError('post-adaptation evaluation changed the frozen owner')
    gate=component_gate(reports,post,preservation,initial_marker_exact,new_marker_exact)
    result=dict(seed=seed,offsets=offsets,token_ids=ids,initial_discovery=discovered,
        initial_discovery_sha256=disc_sha,initial_profile=profile,initial_profile_sha256=sha,initial_marker_exact=initial_marker_exact,
        new_discovery=new,new_discovery_sha256=new_sha,expanded_profile=expanded,expanded_profile_sha256=expanded_sha,
        new_marker_exact=new_marker_exact,extension=extension,projector_sha256=w_sha,frozen_projector_verified=True,
        calibration_pair_count=len(new_pairs),training=training,reports=reports,post_extension=post,
        preservation=preservation,component_gate=gate,
        elapsed_seconds=time.monotonic()-start,release_permitted=False)
    return result


def export_evidence(report,directory):
    if [r['seed'] for r in report['results']]!=report['seeds'] or len(set(report['seeds']))!=len(report['seeds']):
        raise ValueError('incomplete/duplicate seed panel')
    rows=[];results=[]
    for arm in report['results']:
        seed=arm['seed'];_,_,groups=panel(seed)
        def pack(stage,name,key,r):
            placement,marker,count=key.split(':');cell=(placement,int(marker),int(count))
            cases=groups[name,*cell];by={c.sequence.case_id:c for c in cases}
            if dual_contrasts(cases,r)!=r['contrasts']:raise ValueError('inconsistent native role contrasts')
            for row in r['rows']:
                c=by[row['case_id']];receipt=row['research_role_boundary']
                rows.append(dict(seed=seed,stage=stage,group=name,cell=key,case_id=row['case_id'],prompt=c.sequence.prompt,
                    expected_ids=' '.join(map(str,row['expected_ids'])),decision_ids=' '.join(map(str,row['decision_ids'])),
                    observed_output=row['observed_output'],completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                    physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions'],
                    profile_sha256=receipt['profile_sha256'],chosen_pole_sha256=receipt['chosen_pole_sha256'],
                    kept_positions=' '.join(map(str,receipt['kept_positions'])),fallback_reason=receipt['fallback_reason'] or ''))
            return {k:v for k,v in r.items() if k!='rows'}
        metrics={}
        for stage,entry in arm['reports'].items():
            metrics[stage]=dict(retention=entry['retention'],groups={name:dict(paired=g['paired'],
                cells={k:pack(stage,name,k,r) for k,r in g['cells'].items()}) for name,g in entry['groups'].items()})
        post={name:dict(paired=g['paired'],cells={k:pack('post_extension',name,k,r) for k,r in g['cells'].items()})
              for name,g in arm['post_extension'].items()}
        results.append({**{k:v for k,v in arm.items() if k not in ('reports','post_extension')},'metrics':metrics,'post_extension':post,
                        'component_gate':component_gate(arm['reports'],arm['post_extension'],arm['preservation'],arm['initial_marker_exact'],arm['new_marker_exact'])})
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[87,88,89,90,91])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        r=run_seed(seed);results.append(r)
        a=r['reports']['stage3']['groups']['reserve']['cells'];b=r['post_extension']['reserve']['cells']
        print(seed,'markers recovered',r['initial_marker_exact'],r['new_marker_exact'],'new before/after',
              [(label(c),a[label(c)]['exact'],b[label(c)]['exact']) for c in NEW],flush=True)
        report=dict(schema='ziwago.research.boundary_discovery.v1',seeds=args.seeds,results=results,release_permitted=False)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
