"""16-world qualification of role layouts and matched-width key operators.

Run from repository root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
    experiments.knowledge_core_unification.decoupled_hdc_zap.geometry_benchmark

Detached mathematical experiment only. Tests use *native HMT.encode* on
synthetic canonical SDRs, not live BPE/organism updates, physical ticks,
learned semantic acquisition, HKB, EOS or generation. No values are selected
from the held seed results; all candidate layouts and arms remain visible.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

from ziwago.core import harmonic_microzones as hmt
from .geometry import GeometryComposer, Knowledge, Layout, TensorSketch

DIMENSIONS = (256, 512)
LAYOUTS = ((24,24,16), (22,22,20), (20,20,24), (16,16,32), (32,16,16), (16,32,16))
SEEDS = (26001,26003,26007,26009,26011,26013,26017,26019,
         27001,27003,27007,27009,27011,27013,27017,27019)
ARMS = ("flat_signed", "flat_rff", "direct", "hybrid", "tensor")
OBJECTS = 24
CONTEXTS = 8
N = 64


def norm(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n>0)


def bins(rng,n):
    return np.argsort(rng.random((n,8,256)), axis=-1)[...,:5].astype(np.int64)


def corrupt(rng, addresses, modules, replacements=1):
    y = addresses.copy()
    for row in y:
        for m in rng.choice(8, modules, replace=False):
            candidates = np.setdiff1d(np.arange(256), row[m], assume_unique=True)
            row[m, rng.choice(5, replacements, replace=False)] = rng.choice(candidates, replacements, replace=False)
    return y


def case(seed):
    rng = np.random.default_rng(seed)
    values, contexts = bins(rng, OBJECTS), bins(rng, CONTEXTS)
    # Sixteen distinct unordered pairs, with both orderings and independent
    # contexts. Deliberately hard negatives share two of the three roles.
    candidates = [(a,b) for a in range(OBJECTS) for b in range(a+1,OBJECTS)]
    triples = []
    for pos in rng.choice(len(candidates), 16, replace=False):
        a, b = candidates[pos]
        c0, c1 = rng.choice(CONTEXTS, 2, replace=False)
        triples.extend(((a,b,c0),(a,b,c1),(b,a,c0),(b,a,c1)))
    triples = np.array(triples, dtype=np.int64)
    used = set(map(tuple,triples))
    # Held combinations never appeared in the registered set; all symbols
    # (not combinations) are known in the independent source codebook.
    transfer = []
    while len(transfer) < 128:
        a,b = rng.choice(OBJECTS,2,replace=False)
        q = (a,b,int(rng.integers(CONTEXTS)))
        if q not in used:
            transfer.append(q)
            used.add(q)
    transfer = np.asarray(transfer)
    def source(rows):
        return (values[rows[:,0]], values[rows[:,1]], contexts[rows[:,2]])
    src = source(triples)
    clean = tuple(hmt.encode(q) for q in src)
    noise2 = tuple(hmt.encode(corrupt(rng,q,2)) for q in src)
    noise4 = tuple(hmt.encode(corrupt(rng,q,4)) for q in src)
    severe = tuple(hmt.encode(corrupt(rng,q,8,2)) for q in src)
    new = tuple(hmt.encode(q) for q in source(transfer))
    new_noisy = tuple(hmt.encode(corrupt(rng,q,2)) for q in source(transfer))
    return clean, noise2, noise4, severe, new, new_noisy, hmt.encode(values), transfer


def fields(layout, sources):
    return tuple(layout.select_hmt(x,i) for i,x in enumerate(sources))


def flat_key(fields, projection, phase=None):
    data = np.concatenate(tuple(norm(f) for f in fields), axis=-1)
    projected = data @ projection
    if phase is not None:
        projected = np.cos(projected + phase)
    key = np.where(projected>=0, 1., -1.)
    key = np.where(np.any(data!=0, axis=-1, keepdims=True), key, 0.)
    return key.astype(np.float32)


def evaluate(clean_keys, noise2, noise4, severe, transfer, transfer_noisy, object_prototypes, target_object):
    keys = norm(clean_keys.astype(np.float64))
    c = keys @ keys.T
    no_self = c.copy()
    np.fill_diagonal(no_self, -np.inf)
    truth = np.arange(len(keys))
    def acc(q):
        return float(np.mean(np.argmax(norm(q.astype(np.float64))@keys.T, axis=1)==truth))
    # Transfer is a role-code read, not knowledge acquisition. An absent
    # object-only key (tensor-only case) is represented by null, not chance.
    prototypes = norm(object_prototypes.astype(np.float64))
    def transfer_acc(q):
        if not np.any(prototypes):
            return None
        return float(np.mean(np.argmax(norm(q.astype(np.float64))@prototypes.T,axis=1)==target_object))
    return {
        "clean_top1": acc(clean_keys),
        "noise2_top1": acc(noise2),
        "noise4_top1": acc(noise4),
        "severe_8x2_top1": acc(severe),
        "max_false_cos_mean": float(np.mean(no_self.max(1))),
        "max_false_cos_p95": float(np.quantile(no_self.max(1),.95)),
        "context_swap_cos_mean": float(np.mean(c[truth,truth^1])),
        "role_swap_cos_mean": float(np.mean(c[truth,truth^2])),
        "unseen_combination_object_read": transfer_acc(transfer),
        "unseen_combination_object_read_noise2": transfer_acc(transfer_noisy),
    }


def timed(fn, repeats=7):
    value = fn()
    times=[]
    for _ in range(repeats):
        t = time.perf_counter_ns()
        value = fn()
        times.append((time.perf_counter_ns()-t)/1000.)
    return value,float(np.median(times))


def summarize_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["partition"],row["layout"],row["width"],row["arm"])
        groups[key].append(row)
    output = []
    metrics = ("clean_top1","noise2_top1","noise4_top1","severe_8x2_top1","max_false_cos_mean","max_false_cos_p95",
               "context_swap_cos_mean","role_swap_cos_mean","unseen_combination_object_read",
               "unseen_combination_object_read_noise2","batch64_us")
    for (split, layout, width, arm), vals in groups.items():
        result={"partition":split,"layout":layout,"width":width,"arm":arm,
                "seeds":[r["seed"] for r in vals],"key_bytes":vals[0]["key_bytes"],
                "parameter_bytes":vals[0]["parameter_bytes"]}
        for m in metrics:
            samples=[r[m] for r in vals]
            result[m]={"mean":float(np.mean(samples)),"std":float(np.std(samples,ddof=1)),"per_seed":samples} if samples[0] is not None else None
        output.append(result)
    return output


def run_layouts():
    rows=[]
    for n,seed in enumerate(SEEDS):
        split="exploratory" if n<8 else "held"
        clean,noisy2,noisy4,severe,new,new_noisy,values,transfer=case(seed)
        for widths in LAYOUTS:
            layout=Layout(widths)
            packs=tuple(fields(layout,s) for s in (clean,noisy2,noisy4,severe,new,new_noisy))
            prototypes=(layout.select_hmt(values,0),
                        np.zeros((OBJECTS,widths[1])), np.zeros((OBJECTS,widths[2])))
            for width in DIMENSIONS:
                rng=np.random.default_rng(seed+width*100)
                flat=rng.normal(size=(64,width)).astype(np.float32)
                phase=rng.uniform(0,2*np.pi,width).astype(np.float32)
                for arm in ARMS:
                    if arm == "flat_signed":
                        fn=lambda fs:flat_key(fs,flat)
                        parameters=flat.nbytes
                    elif arm == "flat_rff":
                        fn=lambda fs:flat_key(fs,flat*2,phase)
                        parameters=flat.nbytes+phase.nbytes
                    else:
                        d={"direct":width,"hybrid":width//2,"tensor":0}[arm]
                        composer=GeometryComposer(layout,width,d,seed+width*100)
                        fn=lambda fs,c=composer:c.compose_many(fs).vector
                        parameters=composer.parameter_nbytes
                    c,elapsed=timed(lambda:fn(packs[0]),repeats=3)
                    q2,q4,qs,t,tn=(fn(p) for p in packs[1:])
                    row={"seed":seed,"partition":split,"layout":"/".join(map(str,widths)),"width":width,"arm":arm,
                         "key_bytes":c.dtype.itemsize*width,"parameter_bytes":parameters,"batch64_us":elapsed}
                    row.update(evaluate(c,q2,q4,qs,t,tn,fn(prototypes),transfer[:,0]))
                    rows.append(row)
    return summarize_rows(rows)


def explicit_hash(plan,a,b):
    """Independent reference, O(a.width*b.width) accumulation; not live path."""
    out=np.zeros((len(a),plan.dimension),dtype=np.float64)
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            bucket=(plan.hashes[0][i]+plan.hashes[1][j])%plan.dimension
            out[:,bucket]+=plan.signs[0][i]*plan.signs[1][j]*a[:,i]*b[:,j]
    return out


def kernel_audit():
    result=[]
    for m in (43,85,256,512):
        error=[]; equality=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            a,c=norm(rng.normal(size=(2,128,24)))
            b,d=norm(rng.normal(size=(2,128,16)))
            plan=TensorSketch((24,16),m,seed)
            sk=plan(a,b)
            expected=explicit_hash(plan,a,b)
            equality.append(float(np.max(np.abs(sk-expected))))
            exact=np.sum(a*c,axis=1)*np.sum(b*d,axis=1)
            estimate=np.sum(sk*plan(c,d),axis=1)
            error.extend(estimate-exact)
        rng=np.random.default_rng(26)
        a,b=norm(rng.normal(size=(2048,24))), norm(rng.normal(size=(2048,16)))
        plan=TensorSketch((24,16),m,26)
        _,fft_us=timed(lambda:plan(a,b))
        _,direct_us=timed(lambda:explicit_hash(plan,a,b))
        result.append({"dimension":m,"independent_seed_count":len(SEEDS),"kernel_samples":len(error),
                       "max_fft_explicit_abs_error":max(equality),"kernel_rmse":float(np.sqrt(np.mean(np.square(error)))),
                       "kernel_mean_signed_error":float(np.mean(error)),"parameter_bytes":plan.parameter_nbytes,
                       "fft_batch2048_us_median7":fft_us,"explicit_pair_accum_batch2048_us_median7":direct_us,
                       "hypothetical_full_outer_bytes_per_sample":24*16*8,
                       "sketch_output_bytes_per_sample":m*8})
    return result


def sparse_audit():
    rng=np.random.default_rng(83)
    records=[]
    h=Knowledge.from_hmt(*(hmt.encode(bins(rng,3))),dtype=np.float32)
    frozen=h.identity
    for width in DIMENSIONS:
        composer=GeometryComposer(h.layout,width,width//2,seed=8)
        for selected in ((),(0,),(0,2),(0,1,2)):
            x,us=timed(lambda:composer.compose(h,active=selected),31)
            records.append({"width":width,"active":list(selected),"coordinates_computed":x.active_coordinates,
                            "direct_multiply_accumulates":x.direct_operations,"tensor_input_coordinates":x.tensor_input_coordinates,
                            "fft_forward_calls":x.fft_forward_calls,"fft_inverse_calls":x.fft_inverse_calls,
                            "output_bytes":x.vector.nbytes,"canonical_h_bytes":h.nbytes,
                            "parameter_bytes":composer.parameter_nbytes,"single_key_us_median31":us,
                            "knowledge_identity_preserved":h.identity==frozen})
    return records


def main():
    p=Path(__file__).with_name("geometry_summary.json")
    started=time.perf_counter()
    document={
        "schema":"decoupled_hdc_zap.geometry.v1",
        "scope":"Detached HMT source geometry; no physical organism ticks, native HKB, learned semantic acquisition, EOS or free generation.",
        "source_hmt_sha256":hashlib.sha256(Path(hmt.__file__).read_bytes()).hexdigest(),
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.system(),
                       "machine":platform.machine(),"timing":"CPU perf_counter; prescribe OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1"},
        "protocol":{"seeds":list(SEEDS),"layout_candidates":[list(x) for x in LAYOUTS],"page_widths":list(DIMENSIONS),
                    "arms":list(ARMS),"knowledge_coords":64,"dtype_page":"float32","registered_triples_per_world":N,
                    "held_unseen_triples_per_world":128,"worlds_exploratory":8,"worlds_held":8,
                    "noise":"replace one of five canonical SDR addresses in each of 2 or 4 random modules per role, and severe condition replaces two of five in all 8 modules; same noise across arms/layouts",
                    "collision":"nearest key among all 64 distinct registered triples (hard conflicting contexts and reversed roles), same width; cosine",
                    "transfer":"object-only source prototypes read unseen trivariate combinations, NOT knowledge acquisition; tensor-only has no object-only key",
                    "budget":"exact 64 canonical coordinates and equal 256/512 FP32 page key width; map parameter bytes separately measured, not total RAM or equal operation count",
                    "direct_control":"flat sign and flat random cosine map dense across 64 coords; split direct maps independently per role; hybrid reserves 1/2 direct and 1/2 sketch, all 3 pair operators"},
        "layout_operator_groups":run_layouts(),
        "tensor_kernel_audit":kernel_audit(),
        "sparse_operator_audit":sparse_audit(),
    }
    document["wall_seconds"]=time.perf_counter()-started
    p.write_text(json.dumps(document,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    print(p, "groups",len(document["layout_operator_groups"]),"wall",round(document["wall_seconds"],3),"s")


if __name__ == "__main__":
    main()
