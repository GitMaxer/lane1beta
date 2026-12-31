"""Re-audit compact historical HKB09 development summaries without raw frames.

This reconstructs allocation/null metrics from the published per-action loss
matrix, not direction signs or residual radii from unavailable native data.
No observed test owner is retuned, reread or represented as a fresh trial.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .contract import require
from .mesh_error import ACTIONS, VERSION
from .mesh_error_benchmark import _allocation


def audit(path):
    raw=path.read_bytes();doc=json.loads(raw)
    require(doc['version']==VERSION and doc['development'] is True, 'historical development summary')
    rows=[]
    for r in doc['records']:
        old=r['primary'];actions=np.array([ACTIONS.index(x) for x in old['actions']])
        loss=np.asarray(r['squared_error'],dtype=float);energy=r['energy']
        calculated=_allocation(loss,actions,energy)
        for k,v in old.items():
            c=calculated[k]
            if type(v) is float:require(np.isclose(v,c,rtol=1e-12,atol=1e-14), 'archived allocation mismatch')
            else:require(v==c,'archived allocation mismatch')
        gate=r['gate'];both=gate['both'];status=gate['status'];n=len(actions)
        require(sum(status.values())==2*n and gate['individual']==sum(v for k,v in status.items() if k.endswith('.inferred')),
                'archived issuance totals')
        require(status.get('sustain.inferred',0)==both and status.get('withdraw.inferred',0)>=both,
                'paired admission consistency')
        def direction(d,total):
            if not total:
                require(d is None, 'empty issued cohort')
                return dict(total=0,correct=0,wrong=0,neutral=0)
            require(sum(d[k] for k in ('correct','wrong','refused'))==total,'direction denominator')
            return dict(total=total,correct=d['correct'],wrong=d['wrong'],neutral=d['refused'])
        rows.append(dict(seed=r['capture']['seed'],allocation_recomputed=True,
            same_depth_pass=calculated['pass'],mean_blocks=calculated['mean_blocks'],
            same_depth_reduction=calculated['reduction'],form_preserving_reduction=calculated['form_preserving_reduction'],
            group_at_least_as_good=calculated['group_at_least_as_good'],group_permutations=calculated['group_permutations'],
            form_slot_action_counts=calculated['form_slot_action_counts'],
            posthoc_minimum_changes_to_form_only=calculated['posthoc_minimum_changes_to_form_only'],
            form_only_assignment_degenerate=calculated['form_only_assignment_degenerate'],
            whole_panel_sign_reported_not_recomputed=direction(r['pre_gate'],n),
            issued_pair_sign_reported_not_recomputed=direction(gate['pair_scores'],both),
            withdraw_only=status.get('withdraw.inferred',0)-both,
            held_radius_misses=None,held_group_radius_misses=None))
    require([r['seed'] for r in rows]==doc['seeds'], 'archived seed coverage')
    return dict(scope='compact historical development audit; no raw frames, no new physical ticks',
        input_sha256=sha256(raw).hexdigest(),rows=rows,
        tested_owners=len(rows),same_depth_passes=sum(r['same_depth_pass'] for r in rows),
        form_only_owners=sum(r['form_only_assignment_degenerate'] for r in rows),
        held_radius_misses_available=False, fresh_HKB09_owner_results_available=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--in',dest='source',type=Path,
        default=Path(__file__).parent/'mesh_evidence/error_development.json');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':main()
