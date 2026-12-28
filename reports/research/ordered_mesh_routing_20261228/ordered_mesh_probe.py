"""Detached CPU research only: static destination CSR, original edge-slot order.

No runtime patch is installed on import. Native zonal projection only, B=1.
This is not a GPU kernel and not a native/G3 language qualification.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import platform
import statistics
import time
from unittest.mock import patch
import weakref

import numpy as np
import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256

SOURCE_PIN = "66bd740a94804974921c4d4e96e6f6cfeeb805ce"
STOCK = mc._project_zonal_events


def raw_sha(t: torch.Tensor) -> str:
    """Raw contiguous tensor bytes (no numerical equality/signed-zero folding)."""
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _require_tensor(t, dtype, shape=None):
    if (type(t) is not torch.Tensor or t.device.type != "cpu" or
            t.dtype != dtype or t.layout != torch.strided or
            not t.is_contiguous() or t.requires_grad or
            t.is_neg() or t.is_conj() or (shape is not None and tuple(t.shape) != shape)):
        raise ValueError("outside ordinary contiguous CPU detached tensor scope")


def _version(t):
    try:
        return int(t._version)
    except RuntimeError as exc:
        raise ValueError("topology must expose a version") from exc


@dataclass(frozen=True)
class ReversePlan:
    """Only immutable topology slot IDs/offsets; never stores dynamic W.

    Scope to the original target tensor identity/version/raw SHA and CPU layout.
    This is NOT a persistent organism owner binding, concurrent cache, or
    stand-alone authority to change/restore/learn. Reprepare after restore,
    replacement, migration or any in-place topology edit.
    """
    shape: tuple[int, int, int]
    target_ref: weakref.ReferenceType
    target_version: int
    target_sha256: str
    offsets_bytes: bytes
    ordinals_bytes: bytes
    max_in_degree: int

    @property
    def offsets(self):
        return np.frombuffer(self.offsets_bytes, dtype=np.int32)

    @property
    def ordinals(self):
        return np.frombuffer(self.ordinals_bytes, dtype=np.int32)

    def verify(self, targets):
        _require_tensor(targets, torch.long, self.shape)
        if targets is not self.target_ref():
            raise ValueError("topology owner/replacement mismatch; reprepare")
        if _version(targets) != self.target_version:
            raise ValueError("topology version changed; reprepare")
        if raw_sha(targets) != self.target_sha256:
            raise ValueError("topology bytes changed; reprepare")


def prepare(targets: torch.Tensor) -> ReversePlan:
    """O(E) counted offsets + stable one-time integer sort, no per-tick sort.

    For exact target (z, s, slot), global original ordinal = (z*P+s)*K+slot.
    Every ordinal appears once, including duplicate destination slots.
    The sort algorithm's time complexity is not assumed to be linear.
    """
    _require_tensor(targets, torch.long)
    if targets.ndim != 3:
        raise ValueError("target geometry must be [zones,population,K]")
    z, p, k = targets.shape
    if min(z, p, k) <= 0 or k > p or z*p*k >= np.iinfo(np.int32).max:
        raise ValueError("invalid or int32-unrepresentable geometry")
    t = targets.numpy()
    if np.any(t < 0) or np.any(t >= p):
        raise ValueError("destination out of range")
    d = (t + np.arange(z, dtype=np.int64)[:, None, None]*p).reshape(-1)
    count = np.bincount(d, minlength=z*p)
    offsets = np.concatenate(([0], np.cumsum(count))).astype(np.int32)
    order = np.argsort(d, kind="stable").astype(np.int32)
    return ReversePlan(tuple(targets.shape), weakref.ref(targets), _version(targets),
                       raw_sha(targets), offsets.tobytes(), order.tobytes(), int(count.max()))


def _inputs(plan, spikes, targets, weights, k):
    if type(k) is not int or k != plan.shape[2] or torch.get_default_dtype() != torch.float32:
        raise ValueError("K or default dtype differs from qualified B=1 FP32 scope")
    z, p, _ = plan.shape
    plan.verify(targets)
    _require_tensor(spikes, torch.float32, (z, 1, p))
    _require_tensor(weights, torch.float32, plan.shape)
    # Negative finite inputs are clipped as stock. Weights outside normal
    # nonnegative finite geometry and all NaN/Inf inputs refuse explicitly.
    # An overflow of finite operands is a separate numerical result (tested).
    if not np.isfinite(spikes.numpy()).all():
        raise ValueError("nonfinite spikes")
    w = weights.numpy()
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("nonfinite or negative weights")


def _ordered_core(plan: ReversePlan, spikes: torch.Tensor, weights: torch.Tensor):
    """CPU rank-layer gather: each destination has a sequential dependency.

    Each rank visits distinct destinations; all adds for one destination follow
    increasing original ordinal, starting at +0. Explicit FP32 mul and add
    (not FMA, tree sum, sparse nonzero drop, or np.sum).
    Private function only after checked inputs; fresh W read every invocation.
    NumPy temporaries are per rank, not a persistent second weight tensor.
    """
    z, p, k = plan.shape
    x = spikes.clamp_min(0.0).numpy().reshape(-1)
    w = weights.numpy().reshape(-1)
    offsets, ordinals = plan.offsets, plan.ordinals
    count = offsets[1:]-offsets[:-1]
    out = np.zeros(z*p, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for rank in range(plan.max_in_degree):
            d = np.flatnonzero(count > rank)
            slots = ordinals[offsets[d] + rank]
            product = np.multiply(x[slots//k], w[slots], dtype=np.float32)
            out[d] = np.add(out[d], product, dtype=np.float32)
    return torch.from_numpy(out.reshape(z, 1, p))


def project_ordered(plan, spikes, targets, weights, k, *, allow_sparse=False):
    """Fail closed outside detached ordinary geometry; no implicit dispatch.

    Signature-compatible with stock for an explicitly scoped test closure.
    The flag is not an authorization to skip zero products (including -0).
    """
    if type(allow_sparse) is not bool:
        raise ValueError("allow_sparse must be bool")
    _inputs(plan, spikes, targets, weights, k)
    return _ordered_core(plan, spikes, weights)


def sequential_oracle(spikes, targets, weights, k, *, reverse=False):
    """Independent literal source/slot serial FP32 oracle; not benchmark arm.

    Does not use CSR or rank ordering; original destination scatters are
    visited in source-major order. Optional reversed traversal is negative control.
    """
    z, b, p = spikes.shape
    if b != 1 or tuple(weights.shape) != (z,p,k) or tuple(targets.shape) != (z,p,k):
        raise ValueError("oracle shape")
    a = spikes.clamp_min(0).numpy()
    w, t = weights.numpy(), targets.numpy()
    out = np.zeros((z,1,p), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for zi in range(z):
            for ordinal in (range(p*k-1,-1,-1) if reverse else range(p*k)):
                s, slot = divmod(ordinal, k)
                d = t[zi,s,slot]
                if not 0 <= d < p:
                    raise ValueError("oracle target")
                product = np.multiply(a[zi,0,s], w[zi,s,slot], dtype=np.float32)
                out[zi,0,d] = np.add(out[zi,0,d], product, dtype=np.float32)
    return torch.from_numpy(out)


def comparison(plan, spikes, targets, weights, k):
    ref = STOCK(spikes, targets, weights, k)
    ordered = project_ordered(plan, spikes, targets, weights, k)
    oracle = sequential_oracle(spikes, targets, weights, k)
    return {
        "stock_sha256": raw_sha(ref), "ordered_sha256": raw_sha(ordered),
        "oracle_sha256": raw_sha(oracle),
        "ordered_stock_exact": bits_equal(ordered, ref),
        "ordered_oracle_exact": bits_equal(ordered, oracle),
        "stock_oracle_exact": bits_equal(ref, oracle),
        "output_finite": bool(torch.isfinite(ordered).all()),
    }


def fixture(z, p, density, seed, *, pattern="native_init"):
    mesh = mc.CorticalSynapticMesh(z, p, seed=seed, connections_per_source=4)
    t = mesh.zone_targets
    if pattern == "duplicate":
        t[:,:,1] = t[:,:,0]
    elif pattern == "all_hot":
        t.zero_()
    elif pattern != "native_init":
        raise ValueError("unknown fixture topology")
    gen = torch.Generator().manual_seed(seed+131)
    x = torch.zeros(z*p)
    n = round(density*z*p)
    indices = torch.randperm(z*p, generator=gen)[:n]
    x[indices] = 0.1+torch.rand(n,generator=gen)
    return mesh, x.view(z,1,p)


def geometry(plan):
    count = np.diff(plan.offsets).astype(np.int64)
    hist = np.bincount(count)
    z,p,k = plan.shape
    return dict(shape=list(plan.shape), slots=z*p*k, destinations=z*p,
                max_in_degree=int(count.max()), mean_in_degree=float(count.mean()),
                p50_in_degree=float(np.percentile(count,50)),p95_in_degree=float(np.percentile(count,95)),
                p99_in_degree=float(np.percentile(count,99)), empty_destinations=int((count==0).sum()),
                degree_histogram={str(i):int(v) for i,v in enumerate(hist) if v},
                compact_plan_bytes=len(plan.offsets_bytes)+len(plan.ordinals_bytes),
                conceptual_fp32_products_bytes=4*z*p*k,
                native_int64_targets_bytes=8*z*p*k,
                topology_sha256=plan.target_sha256)


def measurements(fn, repeats=7, calls=25):
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        for __ in range(calls):
            fn()
        samples.append((time.perf_counter_ns()-start)/calls/1000)
    return dict(samples_us=samples, median_us=statistics.median(samples),
                p95_us=float(np.percentile(samples,95)), calls_block=calls)


def benchmark(seed=71):
    """B1, one Torch thread, native initialized topology; alternating arm order."""
    rows=[]
    for z,p in [(4,256),(16,1024)]:
        mesh,_ = fixture(z,p,0.,seed)
        t,w,k = mesh.zone_targets,mesh.zone_connection_weights,mesh.connections_per_source
        plan = prepare(t)
        prep = measurements(lambda:prepare(t), calls=4)
        g = geometry(plan)
        for i,density in enumerate([0.,.001,.01,.02,.1,1.]):
            gen = torch.Generator().manual_seed(seed+100+i)
            n=round(density*z*p)
            x=torch.zeros(z*p)
            idx=torch.randperm(z*p,generator=gen)[:n]
            x[idx] = .01+torch.rand(n,generator=gen)
            x=x.view(z,1,p)
            checks=comparison(plan,x,t,w,k)
            if not all(checks[k] for k in ("ordered_stock_exact","ordered_oracle_exact","stock_oracle_exact")):
                raise AssertionError("ordinary fixture mismatch")
            fns = {"stock": lambda: STOCK(x,t,w,k), "guarded_order": lambda:project_ordered(plan,x,t,w,k),
                   "ordered_core_only":lambda:_ordered_core(plan,x,w)}
            # Rotate and reverse order block-by-block. Same arrays, same process.
            samples={name:[] for name in fns}
            calls=25
            for fn in fns.values(): fn()
            names=list(fns)
            for block in range(7):
                rotated=names[block%3:]+names[:block%3]
                if block%2: rotated=rotated[::-1]
                for name in rotated:
                    start=time.perf_counter_ns()
                    for __ in range(calls): fns[name]()
                    samples[name].append((time.perf_counter_ns()-start)/calls/1000)
            timings={name:dict(samples_us=values,median_us=statistics.median(values),
                               p95_us=float(np.percentile(values,95)),calls_block=calls)
                     for name,values in samples.items()}
            rows.append(dict(kind="projection_benchmark",geometry=g,requested_density=density,
                             actual_nonzero=int(torch.count_nonzero(x)),actual_density=n/(z*p),
                             prep=prep,checks=checks,timings=timings))
    return rows


def _pattern_equal(left,right):
    for name,value in vars(left).items():
        other=getattr(right,name)
        if isinstance(value,torch.Tensor):
            if not isinstance(other,torch.Tensor) or not bits_equal(value,other):
                raise AssertionError(f"pattern mismatch {name}")
        elif value != other:
            raise AssertionError(f"pattern mismatch {name}")


def _mesh_digest(mesh):
    return data_sha256(mc.export_runtime_tree(mesh))


def native_cortical_frames(seed=71, ticks=8, *, telemetry=True):
    """Actual fresh 4×256 native Cortex.step, not a trained Flat/G3 owner.

    Replaying genuine observed event frames in two isolated same-map Mesh
    copies permits full Mesh parity; no synthetic spikes in this panel.
    Legacy cortex path has no physiology owner/context (explicitly reported).
    """
    cortex=mc.SparselyGatedCorticalMoE(4,256,64,seed=seed,collect_telemetry=telemetry)
    left=copy.deepcopy(cortex.synaptic_mesh)
    right=copy.deepcopy(cortex.synaptic_mesh)
    initial_snapshot=mc.export_runtime_tree(left)
    initial_hash=_mesh_digest(left)
    right_snapshot=mc.export_runtime_tree(right)
    right_initial_hash=_mesh_digest(right)
    if initial_hash!=right_initial_hash: raise AssertionError("initial mesh parity")
    p=prepare(right.zone_targets)
    old_target=right.zone_targets
    map0=raw_sha(cortex.synaptic_mesh.zone_targets)
    weights0=raw_sha(cortex.synaptic_mesh.zone_connection_weights)
    tape=[]
    for i in range(ticks):
        # Public native Cortex input; not language, no learning.
        out=cortex.step(torch.full((1,64),0.4+0.4*(i%3)),learn=False,
                        capture_mesh_eligibility=bool(i%2))
        tape.append(out.zone_event_frames[0])
    if map0!=raw_sha(cortex.synaptic_mesh.zone_targets) or weights0!=raw_sha(cortex.synaptic_mesh.zone_connection_weights):
        raise AssertionError("captured projection map/weights changed under no-learning")
    receipts=[]
    for i,f in enumerate(tape):
        kw=dict(chemistry=f.chemistry,tick_id=f.tick_id,capture_eligibility=bool(i%2),
                prediction_error_by_zone=f.prediction_error_by_zone)
        a=left.integrate(f.spikes_by_zone,f.zone_weights,**kw)
        def candidate(spikes,targets,weights,k,**kwargs):
            return project_ordered(p,spikes,targets,weights,k,**kwargs)
        with patch.object(mc,"_project_zonal_events",candidate):
            b=right.integrate(f.spikes_by_zone,f.zone_weights,**kw)
        _pattern_equal(a,b)
        for name,value in (("activity",f.mesh_activity),("winner_zone",f.mesh_winner_zones),
                           ("final_source",f.mesh_final_source),("zonal_eligibility",f.mesh_zonal_eligibility),
                           ("recurrent_eligibility",f.mesh_recurrent_eligibility)):
            r=getattr(a,name)
            if value is None:
                if r is not None: raise AssertionError("optional capture mismatch")
            elif not bits_equal(r,value): raise AssertionError(f"observed frame mismatch {name}")
        left_hash,right_hash=_mesh_digest(left),_mesh_digest(right)
        if left_hash!=right_hash: raise AssertionError("mesh runtime digest mismatch")
        rec=dict(tick=f.tick_id,active_zones=list(f.active_zone_ids),
                 actual_source_nonzero=int(torch.count_nonzero(f.spikes_by_zone)),
                 actual_final_fresh=int((f.mesh_final_source>=0).sum()),
                 actual_final_recurrent=int((f.mesh_final_source==-2).sum()),
                 actual_final_silent=int((f.mesh_final_source==-1).sum()),
                 spike_sha256=raw_sha(f.spikes_by_zone), route_weights=f.zone_weights.tolist(),
                 activity_sha256=raw_sha(f.mesh_activity), winner_sha256=raw_sha(f.mesh_winner_zones),
                 final_source_sha256=raw_sha(f.mesh_final_source),mesh_state_sha256=left_hash,
                 capture_eligibility=bool(i%2),chemistry_present=f.chemistry is not None,
                 projected=comparison(p,f.spikes_by_zone,right.zone_targets,right.zone_connection_weights,4))
        if not rec["projected"]["ordered_stock_exact"] or not rec["projected"]["ordered_oracle_exact"]:
            raise AssertionError("observed projection mismatch")
        receipts.append(rec)
    final_hash=_mesh_digest(cortex.synaptic_mesh)
    if _mesh_digest(left)!=final_hash or _mesh_digest(right)!=final_hash:
        raise AssertionError("final replay vs actual mesh mismatch")
    left=mc.load_runtime_tree(left,initial_snapshot,_remove_missing_attributes=True)
    right=mc.load_runtime_tree(right,right_snapshot,_remove_missing_attributes=True)
    if _mesh_digest(left)!=initial_hash or _mesh_digest(right)!=right_initial_hash:
        raise AssertionError("isolated Mesh restore mismatch")
    # Explicit invalidation after restore even if map bytes happen to match:
    # replacement identity/version is checked, and candidate is re-prepared.
    restore_invalidated=False
    try: p.verify(right.zone_targets)
    except ValueError: restore_invalidated=True
    # Certain native loads reuse the exact same untouched tensor; always discard
    # a plan at the caller restore boundary (no persistent cache is implemented).
    new=prepare(right.zone_targets)
    new.verify(right.zone_targets)
    return dict(kind="actual_cortex_frames",seed=seed,ticks=ticks,telemetry=telemetry,
                geometry=geometry(new),legacy_context_no_chemistry=True,learning=False,
                initial_mesh_sha256=initial_hash,final_mesh_sha256=final_hash,
                restored_mesh_sha256=_mesh_digest(right),restore_exact=True,
                restore_target_replaced=right.zone_targets is not old_target,
                restore_old_plan_rejected=restore_invalidated,plan_reprepared_after_restore=True,
                frames=receipts)



def adversarial_receipts(seed=71):
    """Raw controls beyond ordinary density panel; fixtures, not biological events."""
    # Collision arithmetic and tail contention, with shared order vs reversal.
    mesh,_=fixture(1,4,0.,seed,pattern="all_hot")
    t,w=mesh.zone_targets,mesh.zone_connection_weights
    w.zero_()
    w[0,0]=torch.tensor([2**24,1.,1.,0.])
    x=torch.tensor([[[1.,0.,0.,0.]]],dtype=torch.float32)
    plan=prepare(t)
    ctr=comparison(plan,x,t,w,4)
    ctr.update(ordered_value=float(project_ordered(plan,x,t,w,4)[0,0,0]),
               reverse_value=float(sequential_oracle(x,t,w,4,reverse=True)[0,0,0]))
    # Quantify duplicate/signed-zero/subnormal and finite-overflow cases.
    m,x=fixture(4,256,.25,seed,pattern="duplicate")
    x.view(-1)[::5]=-0.; m.zone_connection_weights.view(-1)[::11]=-0.
    x.view(-1)[1]=torch.nextafter(torch.tensor(0.),torch.tensor(1.))
    m.zone_connection_weights.view(-1)[4:8]=1.
    p=prepare(m.zone_targets)
    dup=comparison(p,x,m.zone_targets,m.zone_connection_weights,4)
    dup["geometry"]=geometry(p)
    over,_=fixture(1,4,.5,seed,pattern="all_hot")
    x2=torch.ones(1,1,4)
    x2[0,0,0]=torch.finfo(torch.float32).max
    over.zone_connection_weights[0,0,0]=torch.finfo(torch.float32).max
    overflow=comparison(prepare(over.zone_targets),x2,over.zone_targets,over.zone_connection_weights,4)
    # Dense stock projection itself propagates NaN with zero input*NaN
    # weight; candidate intentionally refuses outside validated ordinary domain.
    bad=over.zone_connection_weights.clone()
    bad[0,0,0]=float("nan")
    zero=torch.zeros_like(x2)
    raw_stock=STOCK(zero,over.zone_targets,bad,4)
    rejected=False
    try: project_ordered(prepare(over.zone_targets),zero,over.zone_targets,bad,4)
    except ValueError: rejected=True
    # Highly skewed collision shape vs ordinary graph; not a native owner.
    hot,x3=fixture(1,64,.1,seed,pattern="all_hot")
    hp=prepare(hot.zone_targets)
    hot_record=comparison(hp,x3,hot.zone_targets,hot.zone_connection_weights,4)
    hot_record.update(geometry=geometry(hp), stock=measurements(lambda:STOCK(x3,hot.zone_targets,hot.zone_connection_weights,4),calls=8),
        guarded=measurements(lambda:project_ordered(hp,x3,hot.zone_targets,hot.zone_connection_weights,4),calls=8),
        prep=measurements(lambda:prepare(hot.zone_targets),calls=4))
    return dict(kind="adversarial_fixtures",collision=ctr,duplicate_signed_subnormal=dup,
                finite_overflow=overflow,stock_nan_output_count=int(torch.isnan(raw_stock).sum()),
                stock_nan_bytes=raw_sha(raw_stock),candidate_nan_rejected=rejected,hot_destination=hot_record)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--native-only",action="store_true")
    p.add_argument("--deterministic",action="store_true",
                   help="separate explicit stock PyTorch deterministic-mode run; this may require writable torch cache")
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    if args.deterministic: torch.use_deterministic_algorithms(True)
    rows=[dict(kind="environment",source_pin=SOURCE_PIN,python=platform.python_version(),
               torch=torch.__version__,numpy=np.__version__,torch_threads=torch.get_num_threads(),
               cuda_available=torch.cuda.is_available(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),platform=platform.platform(),
               stock_path='ziwago/cortex/moe_cortex.py')]
    if not args.native_only:
        rows.extend(benchmark(args.seed))
        rows.append(adversarial_receipts(args.seed))
    for telemetry in (False,True): rows.append(native_cortical_frames(args.seed,8,telemetry=telemetry))
    rows.append(native_cortical_frames(args.seed+26,8,telemetry=True))
    for row in rows: print(json.dumps(row,ensure_ascii=False,allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
