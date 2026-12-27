#!/usr/bin/env python3
"""V.14: identical native teaching features at lower physical acquisition debit.

Fresh synthetic NOTE/SCOPE panel; matched full input coverage on both paths.
Oracle work is charged separately. No production default, no G3 admission.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
from tools.probes.deep_research_v_scope import make_core, configure, install
from ziwago.research.scope_coverage import expanded_panel, matched_receipts
from ziwago.research.scope_inventory import FAMILIAR, CROSSED, score_scope
from ziwago.research.native_continual import score_closed_loop, compute_projector_proposal, retention_compare
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.research.reuse_prefill import compare_capture_paths
from ziwago.organism.trainer_handoff import data_sha256


def evaluate(core, a, b, groups):
    out = {}
    for key, cases in groups.items():
        rows = []
        for w in (a, b):
            core.spiking_language_loop.w_projector.copy_(w)
            rows.append(score_closed_loop(core, [c.sequence for c in cases], query_preparation_mode='scope_gate'))
        if rows[0] != rows[1]:
            raise RuntimeError('same-input independent free generation differs')
        out[key] = {**rows[1], 'scope_metrics': score_scope(cases, rows[1]),
                    'oracle_rollouts': len(cases), 'oracle_physical_ticks': sum(r['physical_ticks'] for r in rows[0]['rows']),
                    'paired_report_sha256': data_sha256(rows[1]), 'exact_free_report_parity': True}
    return out


@torch.no_grad()
def run_seed(seed):
    start = time.monotonic()
    ids, offsets, base, groups = expanded_panel(seed)
    core = make_core(seed, ids)
    _, _, _, _, _, policies = configure(core, ids, base, seed)
    install(core, policies, 'informative')
    loop = core.spiking_language_loop
    legacy, reused, stages, records, evaluations = [], [], [], [], {}
    ledger = None
    for stage in range(1, 4):
        pool = groups[f'train{stage}', *FAMILIAR]
        old, new, details = [], [], []
        for c in pool:
            a, b, r = compare_capture_paths(core, c.sequence, query_preparation_mode='scope_gate')
            old.append(a); new.append(b); details.append(r)
            records.append(dict(seed=seed, stage=stage, case_id=c.sequence.case_id,
                                prompt=c.sequence.prompt, target_ids=list(c.sequence.target_ids),
                                vocabulary=list(b.vocabulary), **r))
        matched_receipts(pool, old, loop); matched_receipts(pool, new, loop)
        legacy.extend(old); reused.extend(new)
        ledger = advance_compact_projector(loop, new, **({} if ledger is None else dict(
            prior=ledger['state'], expected_prior_sha256=ledger['state_sha256'])))
        old_w = compute_projector_proposal(loop, legacy)['candidate']
        new_w = compute_projector_proposal(loop, reused)['candidate']
        if not torch.equal(old_w, new_w) or data_sha256(old_w) != data_sha256(new_w) or not torch.equal(new_w, ledger['candidate']):
            raise RuntimeError('same observed training set did not yield exact compact/legacy W')
        loop.w_projector.copy_(new_w)
        a_cost = sum(r['baseline_cost']['physical_acquisition_ticks'] for r in details)
        b_cost = sum(r['cost']['physical_acquisition_ticks'] for r in details)
        stages.append(dict(stage=stage, captures=len(new), observed_positions=sum(r.observed_positions for r in new),
                           eventless_positions=sum(r.eventless_positions for r in new), baseline_ticks=a_cost,
                           reused_ticks=b_cost, saved_ticks=a_cost-b_cost, actual_validation_ticks=a_cost+b_cost,
                           exact_trajectory_captures=len(new), exact_W_sha256=data_sha256(new_w), compact_rebuild_exact=True))
        print(seed, 'stage', stage, 'exact captures', len(new), 'ticks', a_cost, '->', b_cost, flush=True)
        if stage == 1:
            evaluations['stage1'] = evaluate(core, old_w, new_w, {'known_A_crossed': groups['seen1', *CROSSED]})
        if stage == 3:
            evaluations['stage3'] = evaluate(core, old_w, new_w, {
                'known_A_crossed': groups['seen1', *CROSSED],
                'novel_familiar': groups['reserve', *FAMILIAR], 'novel_crossed': groups['reserve', *CROSSED]})
    retention = retention_compare(evaluations['stage1']['known_A_crossed'], evaluations['stage3']['known_A_crossed'])
    return dict(seed=seed, offsets=offsets, training=stages, acquisitions=records, evaluations=evaluations,
                retention_A=retention, elapsed_seconds=round(time.monotonic()-start, 3), release_permitted=False)


def export(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rolls, acquisitions, results = [], [], []
    for r in report['results']:
        acquisitions.extend(r['acquisitions'])
        evaluations = {}
        for stage, groups in r['evaluations'].items():
            evaluations[stage] = {}
            for group, metrics in groups.items():
                for row in metrics['rows']:
                    rolls.append(dict(seed=r['seed'], stage=stage, group=group, case_id=row['case_id'],
                                      family_id=row['family_id'], expected_ids=' '.join(map(str,row['expected_ids'])),
                                      decision_ids=' '.join(map(str,row['decision_ids'])), observed_output=row['observed_output'],
                                      completed_exact=row['completed_exact'], finish_reason=row['finish_reason'],
                                      physical_ticks=row['physical_ticks'], eventless_decisions=row['eventless_decisions'],
                                      oracle_report_equal=True))
                evaluations[stage][group] = {k:v for k,v in metrics.items() if k != 'rows'}
        results.append({**{k:v for k,v in r.items() if k not in ('acquisitions','evaluations')}, 'evaluations': evaluations})
    with (directory/'acquisitions.jsonl').open('w', encoding='utf-8') as f:
        for row in acquisitions:
            f.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    with (directory/'rollouts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rolls[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rolls)
    (directory/'summary.json').write_text(json.dumps({**report, 'results': results}, indent=2, allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[137,139,149]); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evidence-dir', type=Path); args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds): p.error('unique seeds required')
    torch.set_num_threads(1); results = []
    for seed in args.seeds:
        results.append(run_seed(seed))
        report = dict(schema='ziwago.research.reuse_prefill.v1', seeds=args.seeds, results=results,
                      claim='synthetic native acquisition equivalence; no quality gain or hardware energy claim', release_permitted=False)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if args.evidence_dir: export(report, args.evidence_dir)
    return 0


if __name__ == '__main__': raise SystemExit(main())
