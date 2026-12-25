"""Frozen-state external conductance distillation for every cortical zone.

The teacher is a real GenesisSynapse.drive call. We fit ONLY slow weights
against captured conductance, using its own input threshold, structural mask,
fast weights, resource/STP values, and sample-specific PDSR gates. Groups
share an instantaneous synaptic state as in the native API; different groups
may carry different states. No recurrent state is inferred or advanced here.
This is not BPTT, language learning, a real organism import, or G3 assimilation.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import math
import time
from typing import Mapping, Sequence

import torch

from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD
from .external_slot_weights import ZONE_SYNAPSES, compile_zone_slow_weights, project_slow_weights

RULE_ID = "cortex_frozen_conductance_distillation_v1"
REFINEMENT_MODE = "chemistry_gain_only"


def _hash(t):
    v = t.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(v.shape), str(v.dtype))).encode("ascii"))
    h.update(memoryview(v.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def _owned(value):
    return value.detach().cpu().clone()


@dataclass(frozen=True)
class DriveCapture:
    x: torch.Tensor
    hint: torch.Tensor | None
    pre_open: torch.Tensor
    post_open: torch.Tensor
    fast: torch.Tensor
    resources: torch.Tensor
    stp_gain: float
    target: torch.Tensor
    mask_sha256: str
    teacher_slow_sha256: str
    pdsr: bool
    block_size: int
    sign: str


@torch.no_grad()
def capture_native_drive(teacher, x, hint=None):
    """Record actual native conductance before advancing any physiology.

    Call on an isolated teacher snapshot: drive can write native telemetry,
    but this function does not change weights, resources or clock state.
    """
    if not torch.is_tensor(x) or x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("Drive capture requires a nonempty [sample, input] tensor")
    if hint is not None and not bool(torch.isfinite(hint).all()):
        raise ValueError("Nonfinite apical hints are not accepted as external evidence")
    fast, resources = _owned(teacher.w_fast), _owned(teacher.u_syn)
    gain = float(teacher.stp_gain)
    teacher_digest = _hash(teacher.w_slow)
    target, gate = teacher.drive(x, apical_subspace_hint=hint, return_transmission_gate=True)
    if gate is None:
        pre, post = x.abs() > SPARSE_INPUT_THRESHOLD, torch.ones_like(target, dtype=torch.bool)
    else:
        pre, post = gate
    if (_hash(teacher.w_slow) != teacher_digest or not torch.equal(_owned(teacher.w_fast),fast)
            or not torch.equal(_owned(teacher.u_syn),resources) or float(teacher.stp_gain) != gain):
        raise RuntimeError("Native drive changed captured synaptic parameters")
    capture = DriveCapture(_owned(x), _owned(hint) if hint is not None else None,
                           _owned(pre), _owned(post), fast, resources, gain, _owned(target),
                           _hash(teacher.mask), teacher_digest, bool(teacher.enable_block_sparse),
                           int(teacher.block_size), str(teacher.cfg.sign))
    _validate_capture(teacher, capture)
    return capture


def _validate_capture(synapse, c):
    shape = tuple(synapse.w_slow.shape)
    if (not isinstance(c, DriveCapture) or c.mask_sha256 != _hash(synapse.mask)
            or c.pdsr != bool(synapse.enable_block_sparse) or c.block_size != int(synapse.block_size)
            or c.sign != synapse.cfg.sign or c.x.ndim != 2 or c.x.shape[1] != shape[1]
            or c.x.shape[0] == 0 or c.target.shape != (c.x.shape[0],shape[0])
            or c.fast.shape != shape or c.resources.shape != shape
            or c.pre_open.shape != c.x.shape or c.post_open.shape != c.target.shape
            or c.pre_open.dtype != torch.bool or c.post_open.dtype != torch.bool
            or not math.isfinite(c.stp_gain) or c.stp_gain < 0):
        raise ValueError("Capture disagrees with receiver mask, shape or native PDSR contract")
    if any(not t.is_floating_point() or not torch.isfinite(t).all() for t in (c.x,c.target,c.fast,c.resources)):
        raise ValueError("Nonfinite or nonfloating conductance evidence")
    if bool(((c.resources < 0) | (c.resources > 1)).any()):
        raise ValueError("Invalid native resource state")
    expected_pre = c.x.abs() > SPARSE_INPUT_THRESHOLD
    if not torch.equal(c.pre_open, expected_pre):
        raise ValueError("Captured presynaptic threshold does not match native input")
    if c.pdsr and not bool(expected_pre.any()):
        expected_post = torch.zeros_like(c.post_open)
    elif not c.pdsr or c.hint is None:
        expected_post = torch.ones_like(c.post_open)
    else:
        hint = c.hint
        if not hint.is_floating_point() or not torch.isfinite(hint).all():
            raise ValueError("Invalid PDSR hint")
        if hint.ndim == 1: hint=hint.unsqueeze(0)
        if hint.ndim != 2 or hint.shape[1] != shape[0] or hint.shape[0] not in (1,len(c.x)):
            raise ValueError("Invalid PDSR hint geometry")
        hint=hint.expand(len(c.x),-1); block=max(4,c.block_size)
        if shape[0] % block: hint=torch.nn.functional.pad(hint,(0,block-shape[0]%block),value=float('-inf'))
        expected_post=(hint.reshape(len(c.x),-1,block).amax(dim=-1)>=-.25).repeat_interleave(block,1)[:,:shape[0]]
    if not torch.equal(c.post_open, expected_post):
        raise ValueError("Captured per-sample PDSR post gate differs from native contract")
    if bool((c.target[~c.post_open] != 0).any()) or bool((c.target[~c.pre_open.any(dim=1)] != 0).any()):
        raise ValueError("Teacher emitted conductance through closed or silent sample")


def frozen_drive(slow, mask, capture):
    """Differentiable native arithmetic under the captured frozen state.

    The native sparse projection may sum only active columns. Dense matmul
    with identical zeroed inputs differs at most by floating reduction error;
    native replay independently measures that difference after fitting.
    """
    x=capture.x.to(slow); pre=capture.pre_open.to(slow.device); post=capture.post_open.to(slow.device)
    x=torch.where(pre,x,torch.zeros_like(x))
    weight=(slow+capture.fast.to(slow))*mask.to(slow.device)*capture.resources.to(slow)*capture.stp_gain
    return (x@weight.T)*post.to(slow.dtype)


@torch.no_grad()
def _metrics(synapse, slow, captures, *, replay=False):
    n=opened=active=0; se=open_se=0.; maximum=0.; replay_max=0.
    replay_syn=copy.deepcopy(synapse) if replay else None
    if replay: replay_syn.w_slow.copy_(slow.to(replay_syn.w_slow))
    for c in captures:
        predicted=frozen_drive(slow,synapse.mask,c)
        err=(predicted-c.target.to(predicted)).float()
        gate=(c.post_open & c.pre_open.any(dim=1)[:,None]).to(err.device)
        n+=err.numel(); opened+=int(gate.sum()); active+=int(gate.any(dim=1).sum())
        se+=float(err.square().sum());open_se+=float(err[gate].square().sum());maximum=max(maximum,float(err.abs().max()))
        if replay:
            replay_syn.w_fast.copy_(c.fast.to(replay_syn.w_fast));replay_syn.u_syn.copy_(c.resources.to(replay_syn.u_syn))
            replay_syn.stp_gain=c.stp_gain
            actual,gates=replay_syn.drive(c.x.to(replay_syn.w_slow),apical_subspace_hint=c.hint,return_transmission_gate=True)
            if gates is not None and (not torch.equal(gates[0].cpu(),c.pre_open) or not torch.equal(gates[1].cpu(),c.post_open)):
                raise RuntimeError("Native candidate replay changed captured PDSR gates")
            actual=actual.to(predicted)
            delta=float((actual-predicted).abs().max())
            replay_max=max(replay_max,delta)
            atol=max(1e-5,8*torch.finfo(predicted.dtype).eps)
            torch.testing.assert_close(actual,predicted,rtol=atol*2,atol=atol)
    return {"samples":sum(len(c.x) for c in captures),"active_samples":active,"outputs":n,
            "open_outputs":opened,"mse_all":se/n if n else None,"mse_open":open_se/opened if opened else None,
            "max_teacher_error":maximum,"native_replay_max_abs_delta":replay_max if replay else None}


def fit_drive_path(synapse, train: Sequence[DriveCapture], heldout: Sequence[DriveCapture], *,
                   epochs=100, learning_rate=.03, anchor=1e-4, replay=True):
    """Fit grouped instantaneous conductance targets by projected batch Adam.

    All train groups contribute to one gradient step/epoch, with explicit
    open-output denominator. Heldout groups are observed only after fitting.
    """
    if type(epochs) is not int or epochs<1 or not math.isfinite(learning_rate) or learning_rate<=0 or not math.isfinite(anchor) or anchor<0:
        raise ValueError("Invalid trainer configuration")
    if not train or not heldout: raise ValueError("Separate train and heldout capture lists required")
    for c in (*train,*heldout): _validate_capture(synapse,c)
    def active_input_ids(groups):
        # Silent controls may recur intentionally; any identical active input
        # row crossing splits is rejected even if grouped differently.
        return {_hash(row) for c in groups for row,live in zip(c.x,c.pre_open.any(dim=1)) if bool(live)}
    if active_input_ids(train) & active_input_ids(heldout):
        raise ValueError("Train/heldout active capture inputs overlap")
    source=synapse.w_slow.detach().float(); source_sha=_hash(synapse.w_slow)
    open_count=sum(int((c.post_open & c.pre_open.any(dim=1)[:,None]).sum()) for c in train)
    if not open_count: raise ValueError("No open training evidence")
    start=time.perf_counter(); mask=synapse.mask.to(source.device); mutable=synapse._mutable_weight_mask().to(source.device)
    before={"train":_metrics(synapse,source,train),"heldout":_metrics(synapse,source,heldout)}
    w=source.clone(); m=torch.zeros_like(w);v=torch.zeros_like(w)
    objective=[]
    for step in range(1,epochs+1):
        # Batch gradient across independently captured states, no full [N,O,I]
        # allocation. Analytic transpose of native frozen conductance map.
        grad=torch.zeros_like(w); loss=0.
        for c in train:
            g=(c.post_open & c.pre_open.any(dim=1)[:,None]).to(w.device)
            residual=(frozen_drive(w,mask,c)-c.target.to(w))*g
            loss+=float(residual.square().sum())/open_count
            x=c.x.to(w)*c.pre_open.to(w.device)
            grad.add_((residual.T@x)*mask*c.resources.to(w)*c.stp_gain,alpha=2/open_count)
        if anchor:
            grad.add_(w-source,alpha=anchor); loss+=float((w-source).square().sum())*.5*anchor
        grad.mul_(mutable)
        m.mul_(.9).add_(grad,alpha=.1);v.mul_(.999).addcmul_(grad,grad,value=.001)
        w=project_slow_weights(synapse,w-learning_rate*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8))
        if not torch.isfinite(w).all(): raise ValueError("Nonfinite fitted weights")
        objective.append(loss)
    fit_time=time.perf_counter()-start
    # Score the actual receiver-dtype candidate, not an unrounded trainer tensor.
    w=project_slow_weights(synapse,w.to(synapse.w_slow))
    after={"train":_metrics(synapse,w,train,replay=replay),"heldout":_metrics(synapse,w,heldout,replay=replay)}
    if _hash(synapse.w_slow)!=source_sha: raise RuntimeError("External fitting mutated receiver")
    return w,{"before":before,"after":after,"fit_seconds_including_baseline":fit_time,
              "objective_first":objective[0],"objective_last":objective[-1],"source_slow_sha256":source_sha,
              "candidate_slow_sha256":_hash(w),"epochs":epochs}


def fit_all_zones(zones: Mapping[str,object], train: Mapping, heldout: Mapping, *,
                  receiver_seed: int, receiver_state_fingerprint: str, **fit_options):
    """Require every numbered zone and all FF/FB/REC paths; never sample zones.

    Returns candidate-only CPU matrices per slot, not a loadable package.
    The explicit fingerprint is caller-provided identity, not proof it was
    computed over every hidden runtime state. A live gate remains mandatory.
    """
    names={f"cortex/{k}" for k in range(len(zones))}
    if (not names or set(zones)!=names or set(train)!=names or set(heldout)!=names):
        raise ValueError("Training must cover every canonical cortical zone")
    if type(receiver_seed) is not int or not isinstance(receiver_state_fingerprint,str) or len(receiver_state_fingerprint)!=64 or any(c not in '0123456789abcdef' for c in receiver_state_fingerprint):
        raise ValueError("Specific receiver seed and state fingerprint required")
    candidates={};reports={}
    for zone in sorted(names):
        if set(train[zone])!=set(ZONE_SYNAPSES) or set(heldout[zone])!=set(ZONE_SYNAPSES):raise ValueError("Missing FF/FB/REC capture path")
        raw={}; receipts={}
        for path in ZONE_SYNAPSES:
            raw[path],receipts[path]=fit_drive_path(getattr(zones[zone],path),train[zone][path],heldout[zone][path],**fit_options)
        compiled=compile_zone_slow_weights(zones[zone],raw,learning_rule_id=RULE_ID,
                live_refinement_mode=REFINEMENT_MODE,allow_projection=False)
        candidates[zone]=compiled.weights;reports[zone]={"paths":receipts,"compiler":compiled.report}
    return {"format":"ziwago.cortex-drive-candidate.v1","receiver_seed":receiver_seed,
            "receiver_state_fingerprint":receiver_state_fingerprint,"learning_rule_id":RULE_ID,
            "live_learning_rule_id":"batched-local-three-factor-option-A","live_refinement_mode":REFINEMENT_MODE,
            "candidate_weights":candidates,"reports":reports,"zones":len(zones),
            "scope":"frozen native conductance distillation, no live import or BPTT; slot candidate only"}
