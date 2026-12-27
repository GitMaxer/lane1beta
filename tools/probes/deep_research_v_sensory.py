#!/usr/bin/env python3
"""Frozen input-only site reliability, matched unit control, real Flat generation."""
from __future__ import annotations
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from tools.probes.deep_research_v_context import make_context_core
from ziwago.research.context_inventory import panel,matched,compare_wrappers,semantic_key,context_component_gate
from ziwago.research.compositional import score_contrasts
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.sensory_reliability import fit_site_reliability,MODES
from ziwago.organism.trainer_handoff import data_sha256


def frame_panel(seed):
    token_ids,offsets,groups=panel(seed)
    # Predeclared placement varies with seed, not inferred using labels.
    position=seed%4
    def move(c,pos):
        words=c.sequence.prompt.split()
        nuisance=words.pop()
        words.insert(pos,nuisance)
        return replace(c,sequence=replace(c.sequence,prompt=' '.join(words)))
    groups={k:tuple(move(c,position) for c in v) for k,v in groups.items()}
    # A separate out-of-alignment challenge, same length; not used for fit.
    groups['shifted_frame',2]=tuple(replace(c,sequence=replace(c.sequence,
        case_id=c.sequence.case_id+':shifted_frame',family_id=c.sequence.family_id+':shifted_frame',
        prompt=' '.join([w for i,w in enumerate(c.sequence.prompt.split()) if i!=position][:(position+1)%4]
                        +[c.sequence.prompt.split()[position]]
                        +[w for i,w in enumerate(c.sequence.prompt.split()) if i!=position][(position+1)%4:])))
        for c in groups['reserve',2])
    return token_ids,offsets,position,groups


def make_sensory_core(seed,token_ids):
    core=make_context_core(seed,token_ids)
    # Every stand-in token (including ID 0) has a leading space so a
    # lexical sensory view is exactly reversible in this fixture.
    core._id_to_token_raw={i:' '+w for w,i in token_ids.items()}
    return core


def unique_receipts(cases,captures,seen):
    """Deduplicate identical native prefill states, never conflicting intents."""
    kept=[];duplicates=0
    for c,r in zip(cases,captures,strict=True):
        if r.case_id!=c.sequence.case_id:raise ValueError('capture identity mismatch')
        prev=seen.get(r.prefill_sha256)
        if prev is None:
            seen[r.prefill_sha256]=(semantic_key(c),r);kept.append(r);continue
        key,old=prev
        if key!=semantic_key(c) or not torch.equal(old.targets,r.targets) or not torch.equal(old.features,r.features):
            raise RuntimeError('identical prefill for distinct semantic or physical observation')
        duplicates+=1
    return kept,duplicates


@torch.no_grad()
def run_arm(seed,mode):
    if mode not in MODES:raise ValueError('unknown arm')
    start=time.monotonic();token_ids,offsets,pos,groups=frame_panel(seed)
    core=make_sensory_core(seed,token_ids);loop=core.spiking_language_loop
    # Only A's paired *prompts* are supplied to reliability calibration.
    pairs=[(a.sequence.prompt,b.sequence.prompt) for a,b in matched(groups['train1',0],groups['train1',1])]
    before=data_sha256(core.export_runtime_state())
    profile,sha=fit_site_reliability(core,pairs)
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('calibration mutated owner')
    core.research_sensory_profile=profile;core.research_sensory_profile_sha256=sha
    report_profile={k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in profile.items()}
    ledger=None;seen={};training=[];reports={};initial={}
    def evaluate(group):
        variants={}
        for w in (0,2):
            c=groups[group,w]
            r=score_closed_loop(core,[x.sequence for x in c],query_preparation_mode=mode)
            variants[str(w)]={**r,'contrasts':score_contrasts(c,r)}
        paired=compare_wrappers(groups[group,0],variants['0'],groups[group,2],variants['2'])
        by={w:{r['case_id']:r['research_sensory_reliability'] for r in variants[w]['rows']} for w in ('0','2')}
        paired['same_raw_ordered_pole']=sum(by['0'][a.sequence.case_id]['raw_ordered_sha256']==by['2'][b.sequence.case_id]['raw_ordered_sha256']
            for a,b in matched(groups[group,0],groups[group,2]))
        paired['same_chosen_pole']=sum(by['0'][a.sequence.case_id]['chosen_pole_sha256']==by['2'][b.sequence.case_id]['chosen_pole_sha256']
            for a,b in matched(groups[group,0],groups[group,2]))
        return dict(variants=variants,paired=paired)
    for stage in range(1,4):
        name=f'train{stage}';ca,cb=groups[name,0],groups[name,1]
        a=[capture_training_sequence(core,c.sequence,query_preparation_mode=mode) for c in ca]
        b=[capture_training_sequence(core,c.sequence,query_preparation_mode=mode) for c in cb]
        diffs=[float((x.features-y.features).norm()) for x,y in zip(a,b,strict=True)
               if not x.eventless_positions and not y.eventless_positions]
        observed,duplicates=unique_receipts(ca+cb,a+b,seen)
        if not observed:raise RuntimeError('no independent physical observations')
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else dict(
            prior=ledger['state'],expected_prior_sha256=ledger['state_sha256'])))
        loop.w_projector.copy_(ledger['candidate'])
        names=[f'seen{stage}'] if stage<3 else ['seen1','seen2','seen3']
        if stage==1:names+=['development']
        if stage==3:names+=['development','reserve']
        out={g:evaluate(g) for g in names}
        initial[f'seen{stage}']=out[f'seen{stage}']
        retention={}
        if stage==3:
            retention={g:{w:retention_compare(initial[g]['variants'][w],out[g]['variants'][w]) for w in ('0','2')}
                       for g in ('seen1','seen2')}
        reports[f'stage{stage}']=dict(groups=out,retention=retention)
        training.append(dict(stage=stage,captures=len(a+b),deduplicated=duplicates,accepted=len(observed),
             eventful=sum(len(x.features) for x in a+b),effective_eventful=sum(len(x.features) for x in observed),
             eventless=sum(x.eventless_positions for x in a+b),physical_ticks=sum(x.physical_ticks for x in a+b),
             paired_feature_count=len(diffs),paired_feature_equal=sum(x==0 for x in diffs),
             paired_feature_mean_l2=sum(diffs)/len(diffs) if diffs else None,
             ledger_tensor_bytes=ledger['persistent_tensor_bytes']))
        print(seed,mode,'stage',stage,'duplicates',duplicates,'equal_features',sum(x==0 for x in diffs),flush=True)
    # Deliberate fixed-length position-transport violation; report separately.
    cases=groups['shifted_frame',2]
    shift=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=mode)
    shift['contrasts']=score_contrasts(cases,shift)
    return dict(seed=seed,mode=mode,offsets=offsets,position=pos,token_ids=token_ids,profile=report_profile,
                profile_sha256=sha,training=training,reports=reports,shifted_frame=shift,
                elapsed_seconds=time.monotonic()-start,release_permitted=False)


def export_evidence(report,directory):
    expected=[(s,m) for s in report['seeds'] for m in report['modes']]
    if [(a['seed'],a['mode']) for a in report['results']]!=expected or len(set(expected))!=len(expected):
        raise ValueError('incomplete or duplicated arm evidence')
    results=[];rows=[]
    for arm in report['results']:
        seed=arm['seed'];mode=arm['mode'];_,_,_,groups=frame_panel(seed)
        metrics={}
        def pack(stage,name,w,r):
            cases={c.sequence.case_id:c for c in groups[name,int(w)]}
            expected_contrasts=score_contrasts(tuple(cases.values()),r)
            if expected_contrasts!=r['contrasts']:raise ValueError('invalid contrast receipt')
            for row in r['rows']:
                c=cases[row['case_id']]
                rows.append(dict(seed=seed,mode=mode,stage=stage,group=name,wrapper=w,case_id=row['case_id'],
                     prompt=c.sequence.prompt,expected_ids=' '.join(map(str,row['expected_ids'])),
                     decision_ids=' '.join(map(str,row['decision_ids'])),observed_output=row['observed_output'],
                     completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                     physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions'],
                     raw_ordered_sha256=row['research_sensory_reliability']['raw_ordered_sha256'],
                     chosen_pole_sha256=row['research_sensory_reliability']['chosen_pole_sha256']))
            return {k:v for k,v in r.items() if k!='rows'}
        for stage,p in arm['reports'].items():
            metrics[stage]=dict(retention=p['retention'],groups={name:dict(paired=g['paired'],
                variants={w:pack(stage,name,w,r) for w,r in g['variants'].items()}) for name,g in p['groups'].items()})
        shift=pack('after_C','shifted_frame','2',arm['shifted_frame'])
        results.append({**{k:v for k,v in arm.items() if k not in ('reports','shifted_frame')},'metrics':metrics,'shifted_frame':shift})
    gates=[]
    for seed in report['seeds']:
        a,b=[r for r in report['results'] if r['seed']==seed]
        gate=context_component_gate(a['reports'],b['reports'])
        # Same-length frame transport is explicitly outside profile alignment.
        if b['shifted_frame']['exact']<a['shifted_frame']['exact']:
            gate['veto_reasons'].append('shifted_frame:exact_regression')
            gate['component_candidate_pass']=False
        if b['shifted_frame']['exact']!=b['shifted_frame']['cases']:
            gate['veto_reasons'].append('shifted_frame:unvalidated_alignment')
            gate['component_candidate_pass']=False
        gates.append(dict(seed=seed,**gate))
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (directory/'summary.json').write_text(json.dumps({**report,'results':results,'gates':gates},indent=2,allow_nan=False)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[67,68,69])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in args.seeds:
        for mode in MODES:
            r=run_arm(seed,mode);results.append(r)
            res=r['reports']['stage3']['groups']['reserve'];print(seed,mode,'reserve',
                [v['exact'] for v in res['variants'].values()],'shifted frame',r['shifted_frame']['exact'],flush=True)
            report=dict(schema='ziwago.research.sensory.v1',seeds=args.seeds,modes=list(MODES),results=results,release_permitted=False)
            args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.evidence_dir:export_evidence(report,args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
