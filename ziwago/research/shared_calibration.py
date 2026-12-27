"""Family-disjoint offline calibration of a fixed, label-free cue gain grid.

Teacher-forced/first-step NLL is an offline label only. A candidate lambda
is selected on calibration families and evaluated unchanged on disjoint
held-out families. Censored cases remain in denominators. No live release.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import re
from collections import defaultdict
from statistics import mean

ARM_NAMES=('lambda0','lambda05','lambda1','e0t1','e1t0','e0t0')
GRID=(('lambda0',0.),('lambda05',.5),('lambda1',1.))
_SHA=re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class ArmOutcome:
    name: str
    status: str
    nll: float | None
    rank: int | None

    def __post_init__(self):
        if self.name not in ARM_NAMES or self.status not in ('scored','eventless','candidate_miss','nonfinite'):
            raise ValueError('invalid intervention outcome')
        if self.status=='scored':
            if (type(self.nll) not in (int,float) or not math.isfinite(self.nll) or self.nll<0
                    or type(self.rank) is not int or self.rank<1):
                raise ValueError('invalid scored outcome')
        elif self.nll is not None or self.rank is not None:
            raise ValueError('censored outcome cannot carry a score')


@dataclass(frozen=True)
class SharedCase:
    case_id: str
    family_id: str
    split: str
    snapshot_sha256: str
    projector_sha256: str
    overlap_lower: float
    outcomes: tuple[ArmOutcome,...]

    def __post_init__(self):
        if (not isinstance(self.case_id,str) or not self.case_id
                or not isinstance(self.family_id,str) or not self.family_id
                or self.split not in ('calibration','heldout')
                or any(not isinstance(x,str) or not _SHA.fullmatch(x)
                       for x in (self.snapshot_sha256,self.projector_sha256))
                or type(self.overlap_lower) not in (int,float) or not math.isfinite(self.overlap_lower)
                or not 0<=self.overlap_lower<=1
                or not isinstance(self.outcomes,tuple) or any(type(o) is not ArmOutcome for o in self.outcomes)
                or tuple(o.name for o in self.outcomes)!=ARM_NAMES):
            raise ValueError('invalid same-snapshot case receipt')


@dataclass(frozen=True)
class CalibrationPolicy:
    overlap_lambda: float
    fit_families: tuple[str,...]
    projector_sha256: str
    fit_case_ids: tuple[str,...]
    fit_snapshot_sha256: tuple[str,...]
    status: str
    selection_rule: str="nll_only"

    def __post_init__(self):
        if (type(self.overlap_lambda) not in (int,float) or self.overlap_lambda not in (0.,.5,1.)
                or not isinstance(self.fit_families,tuple) or not self.fit_families
                or len(set(self.fit_families))!=len(self.fit_families)
                or any(not isinstance(f,str) or not f for f in self.fit_families)
                or not isinstance(self.fit_case_ids,tuple) or not self.fit_case_ids
                or len(set(self.fit_case_ids))!=len(self.fit_case_ids)
                or any(not isinstance(c,str) or not c for c in self.fit_case_ids)
                or not isinstance(self.fit_snapshot_sha256,tuple)
                or len(self.fit_snapshot_sha256)!=len(self.fit_case_ids)
                or len(set(self.fit_snapshot_sha256))!=len(self.fit_snapshot_sha256)
                or any(not isinstance(x,str) or not _SHA.fullmatch(x) for x in self.fit_snapshot_sha256)
                or not isinstance(self.projector_sha256,str) or not _SHA.fullmatch(self.projector_sha256)
                or self.selection_rule not in ("nll_only","rank_guarded")
                or self.status not in ('fit_only_candidate','baseline_selected','insufficient_complete_families')
                or self.status!='fit_only_candidate' and self.overlap_lambda!=0.):
            raise ValueError('invalid research policy')

    def control_for(self,projector_sha256):
        from .shared_cues import SharedCueControl
        if projector_sha256!=self.projector_sha256: raise ValueError('projector binding changed')
        return SharedCueControl('overlap',overlap_lambda=self.overlap_lambda)


def _validate(cases,split):
    if not isinstance(cases,(list,tuple)) or not cases or any(type(c) is not SharedCase or c.split!=split for c in cases):
        raise ValueError('explicit disjoint split cases required')
    if len({c.case_id for c in cases})!=len(cases) or len({c.snapshot_sha256 for c in cases})!=len(cases):
        raise ValueError('duplicate case or state receipt')
    if len({c.projector_sha256 for c in cases})!=1: raise ValueError('projector changed across cases')
    return tuple(cases)


def _family_summary(cases):
    groups=defaultdict(list)
    for c in cases: groups[c.family_id].append(c)
    counts={arm:{s:sum(o.name==arm and o.status==s for c in cases for o in c.outcomes)
                 for s in ('scored','eventless','candidate_miss','nonfinite')}
            for arm in ARM_NAMES}
    common=[c for c in cases if all(o.status=='scored' for o in c.outcomes[:3])]
    family=defaultdict(list)
    for c in common: family[c.family_id].append(c)
    per_arm={}
    for i,(name,_) in enumerate(GRID):
        deltas={f:mean(c.outcomes[i].nll-c.outcomes[0].nll for c in rows) for f,rows in family.items()}
        wins=sum(d<0 for d in deltas.values())
        per_arm[name]={'mean_paired_nll_delta':mean(deltas.values()) if deltas else None,
                       'families_improved':wins,'family_deltas':deltas,
                       'paired_top1_delta':mean(
                           mean(int(c.outcomes[i].rank==1)-int(c.outcomes[0].rank==1) for c in rows)
                           for rows in family.values()) if family else None,
                       'paired_mean_rank_delta':mean(
                           mean(c.outcomes[i].rank-c.outcomes[0].rank for c in rows)
                           for rows in family.values()) if family else None}
    factor=defaultdict(list)
    for c in cases:
        if all(c.outcomes[i].status=='scored' for i in (0,3,4,5)):
            factor[c.family_id].append(c.outcomes[0].nll-c.outcomes[3].nll-c.outcomes[4].nll+c.outcomes[5].nll)
    return {'families':len(groups),'cases':len(cases),'complete_lambda_cases':len(common),
            'complete_lambda_families':len(family),'censored_by_arm':counts,'grid':per_arm,
            'factorial_complete_cases':sum(map(len,factor.values())),
            'factorial_family_mean_nll_interaction':mean(mean(x) for x in factor.values()) if factor else None,
            'mean_observed_shared_mass_lower':mean(c.overlap_lower for c in cases)}


def fit_policy(calibration_cases,*,selection_rule="nll_only"):
    """Fit-only selection; never receive held-out rows.

    The rank-guarded alternative must be selected before looking at an unused
    validation family set. It may prefer the baseline.
    """
    if selection_rule not in ("nll_only","rank_guarded"):
        raise ValueError("invalid calibration selection rule")
    cases=_validate(calibration_cases,'calibration')
    summary=_family_summary(cases)
    candidate=0.
    status='insufficient_complete_families'
    # Pre-registered conservative rule: no gain selection if any grid row
    # censored or fewer than three independent calibration families.
    if summary['complete_lambda_cases']==len(cases) and summary['complete_lambda_families']>=3:
        eligible=GRID if selection_rule=="nll_only" else tuple(
            pair for pair in GRID if summary['grid'][pair[0]]['paired_top1_delta']>=0.
            and summary['grid'][pair[0]]['paired_mean_rank_delta']<=0.)
        name,lam=min(eligible,key=lambda pair:(summary['grid'][pair[0]]['mean_paired_nll_delta'],pair[1]))
        if lam>0 and summary['grid'][name]['mean_paired_nll_delta'] < -1e-8:
            candidate=lam;status='fit_only_candidate'
        else: status='baseline_selected'
    policy=CalibrationPolicy(candidate,tuple(sorted({c.family_id for c in cases})),cases[0].projector_sha256,
                             tuple(sorted(c.case_id for c in cases)),
                             tuple(sorted(c.snapshot_sha256 for c in cases)),status,selection_rule)
    return policy,summary


def evaluate_policy(policy,heldout_cases):
    if type(policy) is not CalibrationPolicy: raise ValueError('invalid fitted policy')
    cases=_validate(heldout_cases,'heldout')
    if (set(policy.fit_families)&{c.family_id for c in cases}
            or set(policy.fit_case_ids)&{c.case_id for c in cases}
            or set(policy.fit_snapshot_sha256)&{c.snapshot_sha256 for c in cases}):
        raise ValueError('held-out family, case or pretarget receipt leakage')
    if cases[0].projector_sha256!=policy.projector_sha256: raise ValueError('projector binding changed')
    summary=_family_summary(cases)
    key=next(name for name,lam in GRID if lam==policy.overlap_lambda)
    selected=summary['grid'][key]
    complete=summary['complete_lambda_families']>=2 and summary['complete_lambda_cases']==len(cases)
    veto=[]
    if not complete: veto.append('insufficient_complete_heldout')
    if policy.overlap_lambda==0.: veto.append('baseline_selected')
    if selected['mean_paired_nll_delta'] is None or selected['mean_paired_nll_delta']>=0.: veto.append('no_heldout_nll_gain')
    if (selected['paired_top1_delta'] is None or selected['paired_top1_delta']<0.
            or selected['paired_mean_rank_delta'] is None or selected['paired_mean_rank_delta']>0.):
        veto.append('heldout_rank_regression')
    return {'selected_lambda':policy.overlap_lambda,'fit_status':policy.status,'selection_rule':policy.selection_rule,
            'heldout':summary,'selected_heldout_delta':selected,
            'assessment_status':'complete_heldout' if complete else 'insufficient_complete_heldout',
            'component_candidate_pass':not veto,'component_veto_reasons':veto,
            'outcome_labels_used_by_runtime':False,'release_permitted':False,
            'missing_release_evidence':['native_free_generation','retention','continued_learning','exact_g3_capture']}


def load_shared_cases(report):
    """Admit only the explicit same-target-step report contract.

    A digest attests the caller's receipt; neither this parser nor calibration
    can establish genuine independently observed states from JSON alone.
    """
    if (not isinstance(report,dict)
            or report.get('shared_cue_schema')!='ziwago.research.shared_cue_cases.v1'
            or report.get('intervention_scope')!='single_target_step_given_shared_prefix'
            or not isinstance(report.get('shared_cue_cases'),list)):
        raise ValueError('explicit shared-cue report required')
    split=report.get('family_split')
    if not isinstance(split,dict) or split.get('unit')!='semantic_prompt_family':
        raise ValueError('semantic family split required')
    fit=split.get('fit_groups'); held=split.get('evaluation_groups')
    if (not isinstance(fit,list) or not isinstance(held,list)
            or any(not isinstance(f,str) or not f for f in fit+held)
            or len(set(fit))!=len(fit) or len(set(held))!=len(held) or set(fit)&set(held)):
        raise ValueError('disjoint family split required')
    cases={'calibration':[],'heldout':[]}
    for raw in report['shared_cue_cases']:
        if (not isinstance(raw,dict) or set(raw)!={'case_id','family_id','split','snapshot_sha256','projector_sha256','overlap_lower','outcomes'}
                or not isinstance(raw['outcomes'],list)):
            raise ValueError('invalid serialized case')
        try: case=SharedCase(**{**raw,'outcomes':tuple(ArmOutcome(**o) for o in raw['outcomes'])})
        except (TypeError,KeyError) as exc: raise ValueError('invalid serialized outcome') from exc
        allowed=fit if case.split=='calibration' else held
        if case.family_id not in allowed: raise ValueError('case not in declared split')
        cases[case.split].append(case)
    if {c.family_id for c in cases['calibration']}!=set(fit) or {c.family_id for c in cases['heldout']}!=set(held):
        raise ValueError('missing declared family cases')
    return cases
