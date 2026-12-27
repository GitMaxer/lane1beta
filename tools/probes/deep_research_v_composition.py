#!/usr/bin/env python3
"""Predeclared native vs ordered residual vs angle control on balanced symbol pairs.

No target goes into query preparation or free decoder; full registered
tiny vocabulary, actual native greedy production route, no forced EOS.
"""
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
from ziwago.research.compositional import WORDS,inventory,score_contrasts
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,compute_projector_proposal,retention_compare
from ziwago.research.compact_projector import advance_compact_projector

MODES=('native','consistent','angle_control')


def make_composition_core(seed):
    core=make_core(seed)
    core._id_to_token_raw={i:('' if i==0 else ' ')+w for i,w in enumerate(WORDS)}
    index={word:i for i,word in enumerate(WORDS)}
    core.encode_text=lambda text:[index[w.strip().lower()] for w in text.split()]
    return core


@torch.no_grad()
def run_arm(seed, mode):
    if mode not in MODES:raise ValueError('unknown predeclared arm')
    start=time.monotonic();core=make_composition_core(seed)
    loop=core.spiking_language_loop;groups=inventory(seed)
    captures=[];ledger=None;reports={};training=[];initial_known={}
    def evaluate(group):
        cases=groups[group]
        r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=mode)
        return {**r,'contrasts':score_contrasts(cases,r)}
    for stage in range(1,4):
        subset=groups[f'train{stage}']
        observed=[capture_training_sequence(core,c.sequence,query_preparation_mode=mode) for c in subset]
        by={(c.pair,c.operation,c.order):r for c,r in zip(subset,observed)}
        norm_diffs=[]
        for c in subset:
            if c.order==1:continue
            a=by[c.pair,c.operation,0];b=by[c.pair,c.operation,1]
            if len(a.features)==3 and len(b.features)==3:
                norm_diffs.append(float((a.features[0]-b.features[0]).norm()))
        captures.extend(observed)
        ledger=advance_compact_projector(loop,observed,**({} if ledger is None else
                 {'prior':ledger['state'],'expected_prior_sha256':ledger['state_sha256']}))
        direct=compute_projector_proposal(loop,captures)
        if not torch.equal(ledger['candidate'],direct['candidate']):
            raise RuntimeError('cumulative compact versus clean mismatch')
        loop.w_projector.copy_(ledger['candidate'])
        known={f'known{k}':evaluate(f'known{k}') for k in range(1,stage+1)}
        initial_known[f'known{stage}']=known[f'known{stage}']
        reports[f'stage{stage}']={'known':known,'retention':
            {g:retention_compare(initial_known[g],r) for g,r in known.items() if g!=f'known{stage}'}}
        training.append(dict(stage=stage,cases=len(observed),observed_positions=sum(r.observed_positions for r in observed),
              eventless=sum(r.eventless_positions for r in observed),physical_ticks=sum(r.physical_ticks for r in observed),
              receipt_feature_bytes=sum(r.features.numel()*r.features.element_size() for r in observed),
              first_feature_reversal_pairs=len(norm_diffs),first_feature_equal=sum(x==0 for x in norm_diffs),
              first_feature_mean_l2=sum(norm_diffs)/len(norm_diffs) if norm_diffs else None,
              compact_tensor_bytes=ledger['persistent_tensor_bytes'],dense_tensor_bytes=ledger['dense_tensor_bytes'],
              clean_rebuild_bit_exact=True))
    # Both splits were fixed before training. No arm/parameter selection on
    # either split; reserve is opened once for every predeclared arm.
    reports['development']=evaluate('development')
    reports['reserve']=evaluate('reserve')
    return dict(seed=seed,mode=mode,training=training,reports=reports,
                elapsed_seconds=time.monotonic()-start,release_permitted=False)


def export_evidence(report,directory):
    """Preserve exact native decision sequences and compact aggregate receipts."""
    if report.get('schema')!='ziwago.research.composition.v1':
        raise ValueError('unexpected composition report schema')
    expected=[(seed,mode) for seed in report['seeds'] for mode in report['modes']]
    if not expected or len(set(expected))!=len(expected):
        raise ValueError('duplicate or empty predeclared arms')
    actual=[(r['seed'],r['mode']) for r in report['results']]
    if actual!=expected:
        raise ValueError('incomplete or duplicate predeclared arms')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    records=[];summary=[]
    for arm in report['results']:
        seed=arm['seed']; mode=arm['mode'];groups=inventory(seed)
        metrics={}
        for section,r in arm['reports'].items():
            splits=r['known'] if section.startswith('stage') else {section:r}
            for split,group in splits.items():
                cases=groups[split];case_by_id={c.sequence.case_id:c for c in cases}
                contrasts=score_contrasts(cases,group)
                metrics[f'{section}/{split}']={k:v for k,v in group.items() if k not in ('rows','contrasts')}
                metrics[f'{section}/{split}']['contrasts']=contrasts
                for row in group['rows']:
                    case=case_by_id[row['case_id']]
                    records.append(dict(seed=seed,mode=mode,stage=section,split=split,
                        case_id=row['case_id'],prompt=case.sequence.prompt,
                        expected_ids=' '.join(map(str,row['expected_ids'])),
                        decision_ids=' '.join(map(str,row['decision_ids'])),
                        observed_output=row['observed_output'],
                        completed_exact=row['completed_exact'],finish_reason=row['finish_reason'],
                        physical_ticks=row['physical_ticks'],eventless_decisions=row['eventless_decisions']))
        summary.append(dict(seed=seed,mode=mode,training=arm['training'],metrics=metrics,
                 retention={s:r['retention'] for s,r in arm['reports'].items() if s.startswith('stage')},
                 elapsed_seconds=arm['elapsed_seconds'],release_permitted=False))
    with (directory/'rollouts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    (directory/'summary.json').write_text(json.dumps(dict(schema=report['schema'],seeds=report['seeds'],
               modes=report['modes'],results=summary,release_permitted=False),allow_nan=False,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evidence-dir',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    parser.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.modes))!=len(args.modes):
        parser.error('seeds and modes must be unique')
    torch.set_num_threads(1)
    results=[]
    for seed in args.seeds:
        for mode in args.modes:
            r=run_arm(seed,mode);results.append(r)
            res=r['reports']['reserve'];dev=r['reports']['development']
            print(f'{seed} {mode}: dev {dev["exact"]}/44 reserve {res["exact"]}/44 order pairs {res["contrasts"]["order_pair_exact"]}/22 elapsed {r["elapsed_seconds"]:.1f}s',flush=True)
            args.output.write_text(json.dumps(dict(schema='ziwago.research.composition.v1',results=results,
                   seeds=args.seeds,modes=args.modes,release_permitted=False),allow_nan=False,indent=2)+'\n')
    if args.evidence_dir:
        export_evidence(json.loads(args.output.read_text()),args.evidence_dir)
    return 0
if __name__=='__main__':raise SystemExit(main())
