"""Pre-registered 2x2 native CAM intervention and family-level paired effects.

The caller's actual raw free-generation rows are the unit of measurement.
No effect is announced as useful when baseline competence, event coverage or
independent families are missing; CI is descriptive, not G3 acceptance.
"""
from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
from .cam_policy import CAMPolicy

ARM_NAMES=('baseline','ca3_only','cue_only','combined')


def factorial_policies(ca3_read_iteration:int,cue_policy:CAMPolicy):
    if type(cue_policy) is not CAMPolicy or not cue_policy.changes_cues or cue_policy.ca3_read_iteration is not None:
        raise ValueError('Specify an actual cue-only policy; CA3 factor is separate')
    ca3=CAMPolicy(ca3_read_iteration=ca3_read_iteration)
    if ca3.ca3_read_iteration is None:raise ValueError('Explicit CA3 factor required')
    return {'ca3_only':ca3,'cue_only':cue_policy,'combined':replace(cue_policy,ca3_read_iteration=ca3_read_iteration)}


def _rows(report):
    arms=report.get('arms') if isinstance(report,dict) else None
    if not isinstance(arms,dict) or set(arms)!=set(ARM_NAMES) or report.get('same_initial_anchor') is not True:
        raise ValueError('Exact four-arm native comparison required')
    baseline=arms['baseline']['policy']; ca3=arms['ca3_only']['policy']; cue=arms['cue_only']['policy']; combined=arms['combined']['policy']
    from dataclasses import asdict
    planned={'baseline':CAMPolicy(),**factorial_policies(ca3.get('ca3_read_iteration'),CAMPolicy(**cue))}
    if any(arms[k]['policy']!=asdict(v) for k,v in planned.items()):raise ValueError('Native policy factorial mismatch')
    gathered={}
    for name in ARM_NAMES:
        arm=arms[name]; free=arm.get('free_generation',{})
        if arm.get('runtime_state_restored') is not True or free.get('observed_rollout_receipts_verified') is not True:
            raise ValueError('Native raw rollout and rollback evidence required')
        raw=free.get('rows');by_id={}
        if not isinstance(raw,list) or not raw:raise ValueError('Missing free generation cases')
        for row in raw:
            case=row.get('case_id');family=row.get('family_id')
            if not isinstance(case,str) or not case or case in by_id or not isinstance(family,str) or not family:
                raise ValueError('Unique named case/family required')
            if any(type(row.get(k)) is not bool for k in ('completed_correct','content_exact','learned_eos','empty')):
                raise ValueError('Missing raw behavior flags')
            if (type(row.get('eventless_decisions')) is not int or type(row.get('decision_count')) is not int
                    or not 0<=row['eventless_decisions']<=row['decision_count'] or row['decision_count']<=0
                    or type(row.get('physical_ticks')) is not int or row['physical_ticks']<=0):
                raise ValueError('Missing native decision/physical denominators')
            by_id[case]=row
        gathered[name]=by_id
    ids=set(gathered['baseline'])
    if any(set(gathered[k])!=ids or any(gathered[k][i]['family_id']!=gathered['baseline'][i]['family_id'] for i in ids) for k in ARM_NAMES):
        raise ValueError('Factorial arms must share exact case/family identities')
    return gathered


def summarize_factorial(report, *, bootstrap_seed=20261227, bootstrap_draws=2000):
    if type(bootstrap_seed) is not int or bootstrap_seed<0 or type(bootstrap_draws) is not int or not 100<=bootstrap_draws<=10000:
        raise ValueError('Invalid bounded family-bootstrap controls')
    by_arm=_rows(report);ids=sorted(by_arm['baseline']);families=sorted({by_arm['baseline'][i]['family_id'] for i in ids})
    groups={f:[i for i in ids if by_arm['baseline'][i]['family_id']==f] for f in families}
    metrics={'completed_correct':lambda x:float(x['completed_correct']),
             'content_exact':lambda x:float(x['content_exact']),
             'learned_eos':lambda x:float(x['learned_eos']),
             'eventless_fraction':lambda x:x['eventless_decisions']/x['decision_count'],
             'physical_ticks':lambda x:float(x['physical_ticks'])}
    rng=np.random.default_rng(bootstrap_seed)
    # Paired family resampling: same indices across arms and metrics.
    boot=rng.integers(0,len(families),(bootstrap_draws,len(families))) if len(families)>=4 else None
    outcomes={}
    for name,metric in metrics.items():
        m=np.array([[np.mean([metric(by_arm[arm][i]) for i in groups[f]]) for f in families] for arm in ARM_NAMES])
        effects={'ca3_minus_base':m[1]-m[0],'cue_minus_base':m[2]-m[0],
                 'combined_minus_base':m[3]-m[0], 'interaction':m[3]-m[2]-m[1]+m[0]}
        outcomes[name]={'family_macro_arm_means':dict(zip(ARM_NAMES,map(float,m.mean(1)))),
                        'paired_family_effects':{k:{'mean':float(v.mean()),'ci95':np.quantile(v[boot].mean(1),[.025,.975]).tolist() if boot is not None else None} for k,v in effects.items()}}
    base=by_arm['baseline'];covered=sum(any(not base[i]['eventless_decisions'] for i in groups[f]) for f in families)
    return {'schema':'ziwago.cam_factorial.v1','status':'FACTORIAL_DIAGNOSTIC_NOT_ACCEPTED','case_count':len(ids),'families':len(families),
            'baseline_positive_families':sum(any(base[i]['completed_correct'] for i in groups[f]) for f in families),
            'baseline_event_covered_families':covered,'family_bootstrap_available':boot is not None,
            'uncertainty_note':'descriptive paired-family bootstrap; <4 families abstains; no independent seed inference',
            'arms':{a:{'cases':len(ids),'eventless_decisions':sum(x['eventless_decisions'] for x in rows.values()),
                       'decisions':sum(x['decision_count'] for x in rows.values()),'physical_ticks':sum(x['physical_ticks'] for x in rows.values()),
                       'interventions':report['arms'][a]['interventions']} for a,rows in by_arm.items()},
            'metrics':outcomes,'release_permitted':False,'retention_verified':False}
