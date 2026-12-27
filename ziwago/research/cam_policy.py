"""Evaluation-only CAM intervention policy, scoped to one paused receiver.

No learned weights, target IDs, runtime flags, clocks or global model state are
modified. The context variable is process-local and always unwound. A policy
is valid only inside the receiver's native read-only evaluation transaction.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CAMPolicy:
    """Fixed, target-blind controls for native A/B research, not a release gate.

    ``group_episodic_tdr`` tests a *hypothesis* of shared evidence; it does not
    certify that the two sources have common provenance. CA3 retains native
    resonance amplitude, multiplied only by its explicit gain.
    """
    readout_gain: float = 1.
    episodic_gain: float = 1.
    tdr_gain: float = 1.
    ca3_gain: float = 1.
    group_episodic_tdr: bool = False
    group_by_observed_overlap: bool = False
    ca3_read_iteration: int | None = None

    def __post_init__(self):
        for name in ('readout_gain','episodic_gain','tdr_gain','ca3_gain'):
            value = getattr(self, name)
            if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite in [0,1]')
        if (type(self.group_episodic_tdr) is not bool or type(self.group_by_observed_overlap) is not bool
                or (self.group_episodic_tdr and self.group_by_observed_overlap)):
            raise ValueError('Require at most one explicit grouping mode')
        if self.ca3_read_iteration is not None and (type(self.ca3_read_iteration) is not int or not 1 <= self.ca3_read_iteration <= 4096):
            raise ValueError('CA3 read iteration must be a positive bounded integer')

    @property
    def changes_cues(self):
        return self.group_episodic_tdr or self.group_by_observed_overlap or any(getattr(self,k)!=1. for k in ('readout_gain','episodic_gain','tdr_gain','ca3_gain'))


_ACTIVE = ContextVar('ziwago_cam_evaluation_trial', default=None)


def _readonly(core):
    if int(getattr(core, '_evaluation_depth', 0)) <= 0:
        raise RuntimeError('CAM interventions require native read-only evaluation')


@contextmanager
def _evaluation_trial(core, policy: CAMPolicy):
    """Private scope used by the exact-anchor native comparison only."""
    if type(policy) is not CAMPolicy or _ACTIVE.get() is not None:
        raise ValueError('One explicit immutable CAM policy per trial required')
    if int(getattr(core,'_evaluation_depth',0)) != 0:
        raise ValueError('CAM trial must start outside native evaluation')
    dual = getattr(getattr(core,'life',None),'hippo',None)
    hippo = getattr(dual,'episodic',None)
    if policy.ca3_read_iteration is not None and hippo is None:
        raise ValueError('CA3 intervention needs the exact native episodic owner')
    report = {"cue_interventions": 0, "ca3_calls": 0, "ca3_shortened_calls": 0}
    token = _ACTIVE.set((core, hippo, policy, report))
    try:
        yield report
    finally:
        _ACTIVE.reset(token)


def current_cue_policy(core, *, cortical_learning, include_auxiliary_heads):
    """Return a policy only for the exact receiver in a read-only token path."""
    current = _ACTIVE.get()
    if current is None or current[0] is not core or not current[2].changes_cues:
        return None
    _readonly(core)
    if cortical_learning is not False or include_auxiliary_heads is not False:
        raise RuntimeError('CAM cue control is prohibited on teaching paths')
    current[3]["cue_interventions"] += 1
    return current[2]


def current_ca3_steps(owner, nominal_steps):
    """Bound an internal CA3 read window; never alter global physical clocks."""
    current = _ACTIVE.get()
    if current is None or current[1] is not owner or current[2].ca3_read_iteration is None:
        return nominal_steps
    _readonly(current[0])
    result = min(nominal_steps,current[2].ca3_read_iteration)
    current[3]["ca3_calls"] += 1
    current[3]["ca3_shortened_calls"] += int(result < nominal_steps)
    return result


def observed_episodic_tdr_overlap(episodic_receipt, tdr_report):
    """Use actual Pool-C ownership evidence; unknown/unsupported is not disjoint."""
    from .cam_context import native_episode_provenance
    if not isinstance(episodic_receipt,dict) or not isinstance(tdr_report,dict):
        return None
    if 'mesh_source_episode_ids' not in episodic_receipt or 'pool_c_selected' not in tdr_report:
        return None
    try:
        provenance=native_episode_provenance('same-receiver',episodic_receipt=episodic_receipt,tdr_report=tdr_report)
    except ValueError:
        # Do not let unsupported/teacher-assisted evidence become an admitted
        # common lineage. The explicit abstention remains in the arm receipt.
        return None
    return bool(set(provenance['episodic'])&set(provenance.get('tdr',())))


def mix_native_cues(policy, query, previous, readout, episodic, tdr, ca3, *, observed_overlap=None):
    """Explicit tensor control; no token scores or output logits enter here."""
    import torch
    import torch.nn.functional as F
    if type(policy) is not CAMPolicy or not policy.changes_cues:
        raise ValueError('An active cue intervention is required')
    vectors = [query, readout, episodic, tdr, ca3] + ([previous] if previous is not None else [])
    if (not torch.is_tensor(query) or query.ndim!=1 or not query.is_floating_point()
            or any(not torch.is_tensor(v) or v.shape!=query.shape or v.device!=query.device
                   or v.dtype!=query.dtype or not bool(torch.isfinite(v).all()) for v in vectors)):
        raise ValueError('CAM cues require same finite native geometry/device/dtype')
    # Keep query/prefix immutable and use the exact native normalization;
    # constrain shared-group mass only over actually present source directions.
    norm=lambda v:F.normalize(v,p=2,dim=0)
    e=policy.episodic_gain; t=policy.tdr_gain
    if observed_overlap is not None and type(observed_overlap) is not bool:
        raise ValueError('observed overlap must be bool or unknown')
    grouped=policy.group_episodic_tdr or (policy.group_by_observed_overlap and observed_overlap is True)
    if grouped:
        mass=(e if bool(episodic.norm()>0) else 0.)+(t if bool(tdr.norm()>0) else 0.)
        scale=max(1.,mass);e/=scale;t/=scale
    parts=[norm(query)]
    if previous is not None:parts.append(norm(previous))
    for vector,gain in ((readout,policy.readout_gain),(episodic,e),(tdr,t)):
        if gain and bool(vector.norm()>0):parts.append(norm(vector)*gain)
    result=norm(torch.stack(parts).sum(0)+ca3*policy.ca3_gain)
    if not bool(torch.isfinite(result).all()):raise ValueError('Nonfinite CAM cue')
    return result, {'schema':'ziwago.mesh_source_reliability.v1','status':'cam_fixed_research_control',
                    'gate_applied':True,'decoder_logit_path':False,
                    'gains':{'readout':policy.readout_gain,'episodic':e,'tdr':t,'ca3':policy.ca3_gain},
                    'grouping':('shared_source_hypothesis' if policy.group_episodic_tdr else
                                'observed_pool_c_upper_bound' if grouped else
                                'overlap_unavailable_or_not_observed' if policy.group_by_observed_overlap else 'none'),
                    'observed_overlap':observed_overlap,
                    'release_permitted':False}
