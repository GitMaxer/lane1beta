"""Bounded CPU GenesisSynapse write/read-chain experiment, CAM-Dynamics D4.

The observed mechanism is *native synaptic resource state*, not a trained
SNN or Flat. All physical updates use GenesisSynapse.advance_time; all
readouts use GenesisSynapse.drive. Perturbations are exogenous, admissible
presynaptic fractions on disposable same-state clones. No native weights,
current checkpoint, runtime defaults, or teaching rule are altered.

Run: python -m tools.probes.cam_native_stp_chain --seeds 17 29 53 --delays 1 8 32 128
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse, SPARSE_INPUT_THRESHOLD
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_research import cam_credit
from tools.probes.cam_research.cam_credit import (
    ExposureCreditFrame, snapshot_genesis_owner, stp_trace_from_receipts,
)

_MASK = torch.tensor([[True, True, False, True, False],
                      [False, True, True, False, False],
                      [True, False, True, True, False]])
_DTYPE = torch.float32
_AXIS_NAMES = ("early_distributed_a", "early_distributed_b", "disconnected_input")


def _owner_tree(owner):
    """Complete instance-owned data tree of the tiny fixture, including config.

    This is not a full Flat runtime export. The native reusable effective-weight
    cache is deliberately outside GenesisSynapse and not part of this tree.
    It is overwritten by every drive and cannot supply the prior owner's state.
    """
    return {**vars(owner), "cfg": asdict(owner.cfg)}


def _owner_digest(owner, *, resource_omitted=False):
    return data_sha256(_owner_tree(owner), omit_paths=(("u_syn",),) if resource_omitted else ())


def _weight_digest(owner):
    return data_sha256((owner.w_slow, owner.w_fast, owner.mask))


def _source_receipt():
    # Pin the actual implementations this probe directly calls. This is
    # deliberately a selected-source receipt, not the package-wide G3 identity.
    paths = {"native_synapse": Path(inspect.getfile(GenesisSynapse)),
             "native_config": Path(inspect.getfile(USSynapseCfg)),
             "local_credit_reference": Path(inspect.getfile(cam_credit)),
             "probe": Path(__file__)}
    files = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
    return data_sha256(files), files


def _fixture(seed):
    """Fresh toy CPU owner, independent of production or pretrained weights."""
    syn = GenesisSynapse(5, 3, USSynapseCfg(density=1.), name="cam_native_stp_fixture", seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 81000)
    syn.mask.copy_(_MASK)
    syn.w_slow.copy_((.22 + .25*torch.rand(3, 5, generator=gen))*syn.mask)
    syn.w_fast.copy_((.05 + .10*torch.rand(3, 5, generator=gen))*syn.mask)
    syn.u_syn.copy_(.77 + .08*torch.rand(3, 5, generator=gen))
    syn.externally_clocked = True
    syn.learning_enabled = False
    syn.glutamine_rate = .75 + .50*float(torch.rand((), generator=gen))
    syn.stp_gain = .80 + .20*float(torch.rand((), generator=gen))
    # All actual event vectors have admissible finite fractions. The fifth source
    # is structurally disconnected by an explicit fixture mask (negative control).
    write = (.20 + .25*torch.rand(2, 5, generator=gen)).to(_DTYPE)
    held = (.35 + .25*torch.rand(5, generator=gen)).to(_DTYPE)
    dx = torch.zeros(2, 5, 3, dtype=_DTYPE)
    dx[:, :, 0] = torch.tensor([[.40, -.25, .10, .30, 0.],
                                [-.15, .30, .30, -.20, 0.]])
    dx[:, :, 1] = torch.tensor([[-.20, .30, -.35, .15, 0.],
                                [.25, -.20, .10, .30, 0.]])
    dx[:, 4, 2] = torch.tensor([.50, -.20])
    # Target is a fixed, independently seeded terminal drive criterion, not a
    # supervision signal used by native forward or the resource evolution.
    target = .13 + .20*torch.rand(3, generator=gen)
    return syn, write, held, dx, target


def _events(write, held, delay, dx):
    x = torch.cat((write, torch.zeros(delay, write.shape[1], dtype=_DTYPE), held[None, :]), dim=0)
    direction = torch.zeros(len(x), write.shape[1], dx.shape[-1], dtype=_DTYPE)
    direction[:len(write)] = dx
    return x, direction


@torch.no_grad()
def _rollout(anchor, x, anchor_digest, weight_digest):
    """All branches clone exact anchor; final pre-read state is retained."""
    core = copy.deepcopy(anchor)
    start = _owner_digest(core)
    if start != anchor_digest:
        raise AssertionError("same-state clone failed")
    if x.ndim != 2 or x.shape[1] != core.n_pre or not bool(torch.isfinite(x).all()) or bool(((x < 0) | (x > 1)).any()):
        raise ValueError("finite admissible native input fractions required")
    post = torch.zeros(core.n_post, dtype=x.dtype)
    drives = []; resources = [core.u_syn.clone()]
    for i, event in enumerate(x):
        if i == len(x)-1:
            read_owner = copy.deepcopy(core)
        drives.append(core.drive(event).detach().clone())
        core.advance_time(1., s_pre=event, s_post=post, decay_weights=False,
                          plasticity_enabled=False, spend_resource=True)
        resources.append(core.u_syn.clone())
    end = _owner_digest(core)
    exact = _weight_digest(core) == weight_digest and _weight_digest(read_owner) == weight_digest
    if not exact or _owner_digest(anchor) != anchor_digest:
        raise AssertionError("native weights or original anchor changed")
    return {"start": start, "end": end, "weights_exact": exact, "drives": torch.stack(drives),
            "resources": torch.stack(resources), "read_owner": read_owner,
            "trajectory_sha256": data_sha256((x, torch.stack(drives), torch.stack(resources))),
            "read_owner_sha256": _owner_digest(read_owner)}


@torch.no_grad()
def _substitute_resource(owner, expected_resource, held, weight_digest):
    """Measure actual native read on an isolated clone with only u_syn swapped.

    Does not mutate either original read owner. The before/after projected
    digest omits exactly the u_syn tensor (not arbitrary changed attributes).
    """
    original = _owner_digest(owner)
    clone = copy.deepcopy(owner)
    if _owner_digest(clone) != original:
        raise AssertionError("read-state clone failed")
    others_before = _owner_digest(clone, resource_omitted=True)
    if (expected_resource.dtype != clone.u_syn.dtype or expected_resource.shape != clone.u_syn.shape or
            not bool(torch.isfinite(expected_resource).all()) or bool(((expected_resource < .05) | (expected_resource > 1.)).any())):
        raise ValueError("invalid resource intervention")
    clone.u_syn.copy_(expected_resource)
    others_after = _owner_digest(clone, resource_omitted=True)
    swapped_hash = _owner_digest(clone)
    y = clone.drive(held).detach().clone()
    if (others_before != others_after or _owner_digest(clone) != swapped_hash or
            _owner_digest(owner) != original or _weight_digest(clone) != weight_digest):
        raise AssertionError("nonresource state changed in read intervention")
    return y, swapped_hash, others_after


def _same_tensor(a, b):
    return data_sha256(a) == data_sha256(b)


def _loss(drive, target):
    d = drive.double() - target.double()
    return .5*float(torch.sum(d*d))


def _reference(anchor, owner_id, source, x, dx):
    snapshot = snapshot_genesis_owner(anchor, owner_id=owner_id, source_sha256=source, tick=0)
    frames = [ExposureCreditFrame(owner_id, source, t+1, f"{owner_id}/tick-{t+1}", 1.,
                                  row.detach().cpu().numpy(), True) for t,row in enumerate(x)]
    return stp_trace_from_receipts(snapshot, frames, pre_sensitivity=dx.detach().cpu().numpy()), snapshot.snapshot_sha256


def _as_list(value):
    return np.asarray(value, dtype=float).tolist()


def _maxabs(value):
    return float(np.max(np.abs(value)))


def _direct_control(base_read, held, anchor_resource, weights, step):
    """A held-state read-only direction on an actually captured owner."""
    d = torch.tensor([.30,-.20,.15,.25,0.], dtype=_DTYPE)
    original = _owner_digest(base_read)
    result = []
    for h in (step, step/2):
        plus, minus = copy.deepcopy(base_read), copy.deepcopy(base_read)
        if _owner_digest(plus) != original or _owner_digest(minus) != original:
            raise AssertionError("direct read clone mismatch")
        yplus = plus.drive(held+h*d).detach().clone(); yminus = minus.drive(held-h*d).detach().clone()
        if _owner_digest(plus) != original or _owner_digest(minus) != original:
            raise AssertionError("read-only direct perturbation changed owner")
        result.append((yplus.double()-yminus.double()).numpy()/(2*h))
    # The reference read is exactly the plain Genesis contraction with held
    # state, independently copied actual resource at read and source weights.
    pred = float(base_read.stp_gain)*(weights.double().numpy()*anchor_resource.double().numpy()) @ d.double().numpy()
    if _owner_digest(base_read) != original:
        raise AssertionError("direct-control source mutated")
    return {"reference_direct": _as_list(pred), "secant_h": _as_list(result[0]),
            "secant_h_over_2": _as_list(result[1]),
            "max_abs_error": max(_maxabs(result[0]-pred), _maxabs(result[1]-pred)),
            "read_owner_sha256": original, "identical_owner_before_after": True}


def _one_case(seed, delay, step, source):
    anchor, write, held, early_direction, target = _fixture(seed)
    owner_id = f"cam_stp/genesis/{seed}"
    anchor_hash, weight_hash = _owner_digest(anchor), _weight_digest(anchor)
    x, dx = _events(write, held, delay, early_direction)
    reference, reference_snapshot = _reference(anchor, owner_id, source, x, dx)
    base = _rollout(anchor, x, anchor_hash, weight_hash)
    read_base = base["read_owner"]
    y0 = base["drives"][-1]
    u0 = read_base.u_syn.clone()
    # Parent anchor, direct pathway and reference derivative all independent.
    ref_err = _maxabs(base["resources"].numpy()-reference.resources)
    drive_err = _maxabs(base["drives"].numpy()-reference.drives)
    direct = _direct_control(read_base, held, u0, (anchor.w_slow+anchor.w_fast)*anchor.mask, step)
    rows = []
    for k,name in enumerate(_AXIS_NAMES):
        expected = reference.state_sensitivity[-1,:,k]
        expected_direct = reference.direct_sensitivity[-1,:,k]
        expected_loss = float((y0.double()-target.double()).numpy() @ expected)
        arms = []
        for h in (step, step/2):
            # Both perturbations must remain admissible and away from the sparse
            # gate. Later held input is bitwise identical on every trial.
            xp, xm = x+h*dx[:,:,k], x-h*dx[:,:,k]
            for xx in (xp,xm):
                if bool(((xx[:2] <= SPARSE_INPUT_THRESHOLD) | (xx[:2] >= 1.)).any()) or not torch.equal(xx[2:],x[2:]):
                    raise AssertionError("invalid perturbative exposure or held input")
            plus = _rollout(anchor,xp,anchor_hash,weight_hash)
            minus = _rollout(anchor,xm,anchor_hash,weight_hash)
            yp, ym = plus["drives"][-1], minus["drives"][-1]
            po, mo = plus["read_owner"], minus["read_owner"]
            # Block the hidden resource path at read, retaining all other state.
            bp,bph,bp_other = _substitute_resource(po,u0,held,weight_hash)
            bm,bmh,bm_other = _substitute_resource(mo,u0,held,weight_hash)
            # Transplant only the earlier-written resource state onto the base
            # read owner, leaving z_pre, other traces and learning state unchanged.
            sp,sph,sp_other = _substitute_resource(read_base,po.u_syn,held,weight_hash)
            sm,smh,sm_other = _substitute_resource(read_base,mo.u_syn,held,weight_hash)
            sec = (yp.double()-ym.double()).numpy()/(2*h)
            loss_sec = (_loss(yp,target)-_loss(ym,target))/(2*h)
            res_sec = (po.u_syn.double()-mo.u_syn.double()).numpy()/(2*h)
            res_ref = reference.resource_sensitivity[-2,:,:,k]
            blocked_exact = _same_tensor(bp,y0) and _same_tensor(bm,y0)
            swap_exact = _same_tensor(sp,yp) and _same_tensor(sm,ym)
            arms.append({"radius":h, "native_read_plus":_as_list(yp), "native_read_minus":_as_list(ym),
                         "native_read_secant":_as_list(sec), "native_loss_secant":loss_sec,
                         "state_reference_error_linf":_maxabs(sec-expected),
                         "loss_reference_error":abs(loss_sec-expected_loss),
                         "resource_reference_error_linf":_maxabs(res_sec-res_ref),
                         "resource_blocked_read_exact":blocked_exact, "resource_swap_read_exact":swap_exact,
                         "resource_blocked_plus_sha256":bph, "resource_blocked_minus_sha256":bmh,
                         "base_resource_swapped_plus_sha256":sph, "base_resource_swapped_minus_sha256":smh,
                         "blocked_plus_nonresource_sha256":bp_other, "blocked_minus_nonresource_sha256":bm_other,
                         "swapped_plus_nonresource_sha256":sp_other, "swapped_minus_nonresource_sha256":sm_other,
                         "plus_start_sha256":plus["start"], "minus_start_sha256":minus["start"],
                         "plus_read_owner_sha256":plus["read_owner_sha256"], "minus_read_owner_sha256":minus["read_owner_sha256"],
                         "plus_end_sha256":plus["end"], "minus_end_sha256":minus["end"],
                         "plus_trajectory_sha256":plus["trajectory_sha256"], "minus_trajectory_sha256":minus["trajectory_sha256"],
                         "weights_exact":plus["weights_exact"] and minus["weights_exact"]})
        derivative_valid = bool(reference.drive_valid[-1,:,k].all())
        rows.append({"direction":name,"reference_direct":_as_list(expected_direct),"reference_state":_as_list(expected),
                     "reference_delayed_loss_derivative":expected_loss,"reference_valid":derivative_valid,
                     "two_radius_disagreement_linf":_maxabs(np.array(arms[0]["native_read_secant"])-arms[1]["native_read_secant"]),
                     "arms":arms})
    restored = _owner_digest(copy.deepcopy(anchor)) == anchor_hash
    base_duplicate = _rollout(anchor,x,anchor_hash,weight_hash)
    deterministic = (base_duplicate["trajectory_sha256"] == base["trajectory_sha256"] and base_duplicate["end"] == base["end"])
    return {"seed":seed, "delay_ticks":delay,"physical_events":len(x),"owner_id":owner_id,
            "anchor_sha256":anchor_hash,"original_after_sha256":_owner_digest(anchor),
            "weights_sha256":weight_hash,"reference_snapshot_sha256":reference_snapshot,
            "baseline_read_owner_sha256":base["read_owner_sha256"], "baseline_end_sha256":base["end"],
            "baseline_trajectory_sha256":base["trajectory_sha256"],"baseline_repeat_exact":deterministic,
            "restored_clone_exact":restored,"weights_exact":base["weights_exact"],
            "pre_events_sha256":data_sha256(x),"held_input_sha256":data_sha256(held),
            "baseline_held_read":_as_list(y0),"terminal_criterion":_as_list(target),
            "baseline_resource_reference_error_linf":ref_err,"baseline_drive_reference_error_linf":drive_err,
            "direct_control":direct,"distributed_write_directions":rows}


def _integers(values, name, upper):
    if isinstance(values,(str,bytes)):
        raise ValueError(f"{name} list required")
    v = tuple(values)
    if (not v or len(v)>16 or any(type(i) is not int or not 0<=i<=upper for i in v) or len(set(v))!=len(v)):
        raise ValueError(f"{name} must be unique bounded integer values")
    return v


def run_stp_chain(*, seeds:Sequence[int]=(17,29,53), delay_ticks:Sequence[int]=(1,8,32,128),
                  radius=.02):
    """Return JSON-ready experimental evidence from independent CPU fixtures.

    Bounded matrix of seeds × physical silence duration × 3 write directions,
    each with two-radius plus/minus controls. Two directions span multiple
    contacts; a fully disconnected input is a negative control. This routine
    tests a mechanistic sensitivity of a real local synapse, *not* that the
    native learning rule uses the sensitivity or that a task is mastered.
    """
    seeds = _integers(seeds,"seeds",2**31-1)
    delay_ticks = _integers(delay_ticks,"delay_ticks",256)
    if len(seeds)*len(delay_ticks)>32 or len(seeds)*sum(t+3 for t in delay_ticks)>6000:
        raise ValueError("fixture budget exceeded")
    if isinstance(radius,bool) or type(radius) not in (int,float) or not math.isfinite(radius) or not 1e-3<=radius<=.05:
        raise ValueError("radius must be finite and in [.001,.05]")
    rng_before = data_sha256(torch.get_rng_state())
    source, source_files = _source_receipt()
    cases = [_one_case(seed,delay,float(radius),source) for seed in seeds for delay in delay_ticks]
    rows=[r for c in cases for r in c["distributed_write_directions"]]
    arms=[a for r in rows for a in r["arms"]]
    active=[r for r in rows if r["direction"]!="disconnected_input"]
    disconnected=[r for r in rows if r["direction"]=="disconnected_input"]
    anchor_exact = all(c["anchor_sha256"]==c["original_after_sha256"] and c["restored_clone_exact"] and
                       c["baseline_repeat_exact"] and c["weights_exact"] for c in cases)
    arm_exact=all(a["weights_exact"] and a["resource_swap_read_exact"] and a["resource_blocked_read_exact"] for a in arms)
    starts_exact=all(a["plus_start_sha256"]==c["anchor_sha256"] and a["minus_start_sha256"]==c["anchor_sha256"]
                     for c in cases for r in c["distributed_write_directions"] for a in r["arms"])
    rng_exact=data_sha256(torch.get_rng_state())==rng_before
    negative_exact=all(_maxabs(a["native_read_secant"])==0. for r in disconnected for a in r["arms"])
    max_read_error=max(a["state_reference_error_linf"] for a in arms)
    max_loss_error=max(a["loss_reference_error"] for a in arms)
    max_resource_error=max(a["resource_reference_error_linf"] for a in arms)
    max_direct_error=max(c["direct_control"]["max_abs_error"] for c in cases)
    max_reference_resource=max(c["baseline_resource_reference_error_linf"] for c in cases)
    max_reference_drive=max(c["baseline_drive_reference_error_linf"] for c in cases)
    minimum_active=min(_maxabs(a["native_read_secant"]) for r in active for a in r["arms"])
    max_direct_claim=max(_maxabs(r["reference_direct"]) for r in rows)
    reference_valid=all(r["reference_valid"] for r in rows)
    # Pre-registered numerical guard for tiny float32 reference comparison;
    # retain raw discrepancy and both radii, never silently clip failures.
    tolerances={"secant_read_linf":3e-4,"secant_resource_linf":3e-4,"loss_derivative":3e-4,
                "direct_read_linf":3e-4,"resource_trace_linf":8e-6,"drive_trace_linf":8e-6}
    selected_source_unchanged= _source_receipt()[0] == source
    passed=(anchor_exact and arm_exact and starts_exact and rng_exact and negative_exact and selected_source_unchanged and reference_valid and
            minimum_active>0. and max_direct_claim==0. and max_read_error<=tolerances["secant_read_linf"] and
            max_resource_error<=tolerances["secant_resource_linf"] and max_loss_error<=tolerances["loss_derivative"] and
            max_direct_error<=tolerances["direct_read_linf"] and max_reference_resource<=tolerances["resource_trace_linf"] and
            max_reference_drive<=tolerances["drive_trace_linf"])
    return {"schema":"cam.native-stp-chain.v1","status":"PASS_FIXTURE_MECHANISM_ONLY" if passed else "FAIL_FIXTURE_GATE",
            "selected_source_sha256":source,"source_files_sha256":source_files,"selected_source_unchanged":selected_source_unchanged,
            "device":"cpu","dtype":"float32","torch_version":str(torch.__version__),
            "seed_count":len(seeds),"delay_ticks":list(delay_ticks),"cases":cases,
            "summary":{"case_count":len(cases),"direction_count":len(rows),"paired_radius_count":len(arms),
                       "all_anchor_and_restore_exact":anchor_exact,"all_arms_same_anchor":starts_exact,
                       "all_resource_block_swap_and_weight_checks_exact":arm_exact,
                       "global_torch_rng_unchanged":rng_exact,"disconnected_input_exact_zero":negative_exact,
                       "all_reference_derivatives_valid":reference_valid,"max_reference_direct_at_held_read":max_direct_claim,
                       "minimum_observed_active_read_secant_linf":minimum_active,
                       "max_read_secant_reference_error_linf":max_read_error,"max_resource_secant_reference_error_linf":max_resource_error,
                       "max_loss_derivative_reference_error":max_loss_error,"max_direct_read_reference_error_linf":max_direct_error,
                       "max_baseline_resource_reference_error_linf":max_reference_resource,"max_baseline_drive_reference_error_linf":max_reference_drive,
                       "tolerances":tolerances},
            "native_learning_rule_improved":False,"native_flat_transfer_verified":False,"g3_executed":False,"release_permitted":False}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[17,29,53])
    p.add_argument("--delays",type=int,nargs="+",default=[1,8,32,128])
    p.add_argument("--radius",type=float,default=.02)
    p.add_argument("--output",type=Path,help="optional NEW JSON path; never overwritten")
    cfg=p.parse_args(argv)
    report=run_stp_chain(seeds=cfg.seeds,delay_ticks=cfg.delays,radius=cfg.radius)
    payload=json.dumps(report,indent=2,sort_keys=True,allow_nan=False)
    if cfg.output is None:
        print(payload)
    else:
        with cfg.output.open("x",encoding="utf8") as f:
            f.write(payload+"\n")
        print(json.dumps({"status":report["status"],"summary":report["summary"]},sort_keys=True))
    return 0 if report["status"]=="PASS_FIXTURE_MECHANISM_ONLY" else 1


if __name__=="__main__":
    raise SystemExit(main())
