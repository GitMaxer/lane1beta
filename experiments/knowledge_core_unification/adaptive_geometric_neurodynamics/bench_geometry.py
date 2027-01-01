"""Matched-width actual-HMT math audit for seven AGN branch lanes.

Run from workspace root with the pinned multidimensional source in src/:
  PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      python -m experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.bench_geometry

No organism/hypothesis acquisition/tick evidence. Every candidate uses the
same 448-coordinate output and matched event-count budget *within* a source
layout. Compact/full source layouts are separate resource regimes. GOA sees
only independent training combinations; held combinations have no updates.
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
from .agn import AGNEncoder, SparseEventCodec, DEPS, PLANE_ORDER

SOURCE_COMMIT="c2d738dc179d8250ae8279f18220e4b5937a0f83"
HMT_GIT_BLOB="6a656b7ed04d290d66e8826d429f752ed67ea060"
SEEDS=(41001,41003,41007,41009,41011,41013,41017,41019)
LAYOUTS=((24,24,16),(64,64,64))
REGIMES=("isotropic_sdr","shared_3_of_5")
ARMS=("fixed_typed","adaptive_typed","fixed_global","flat_orthogonal_global","adaptive_binary")
BUDGETS=(64,128)
SYMBOLS=24
TRAIN=192
HELD=64


def norm(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>0)


def sources(rng,regime):
    out=np.empty((3,SYMBOLS,8,5),dtype=np.int64)
    for role in range(3):
        for m in range(8):
            anchors=rng.choice(256,3,replace=False)
            rest=np.setdiff1d(np.arange(256),anchors,assume_unique=True)
            for i in range(SYMBOLS):
                out[role,i,m]=rng.choice(256,5,replace=False) if regime=="isotropic_sdr" else np.r_[anchors,rng.choice(rest,2,replace=False)]
    return out


def combos(rng):
    pairs=[(a,b) for a in range(SYMBOLS) for b in range(SYMBOLS)]
    held=[]
    for i in rng.choice(len(pairs),HELD//4,replace=False):
        a,b=pairs[int(i)]
        for c in rng.choice(SYMBOLS,4,replace=False):
            held.append((a,b,int(c)))
    used=set(held)
    train=[]
    while len(train)<TRAIN:
        q=tuple(int(x) for x in rng.integers(0,SYMBOLS,3))
        if q not in used:
            used.add(q)
            train.append(q)
    return np.array(train),np.array(held)


def select(x,width):
    a=x.reshape(x.shape[:-2]+(64,))
    if width==64:
        return a
    keys=np.column_stack([2*PLANE_ORDER[:width//2],2*PLANE_ORDER[:width//2]+1]).ravel()
    return a[...,keys]


def noisy_fields(rng,bins,held,widths):
    out=[]
    for role,w in enumerate(widths):
        addr=bins[role,held[:,role]].copy()
        for row in addr:
            for m in rng.choice(8,2,replace=False):
                candidates=np.setdiff1d(np.arange(256),row[m],assume_unique=True)
                row[m,rng.integers(5)]=rng.choice(candidates)
        out.append(select(hmt.encode(addr,dtype=np.float32),w))
    return out


def orthogonal_control(seed):
    rng=np.random.default_rng(seed+30000)
    q,_=np.linalg.qr(rng.normal(size=(7,7)))
    h=np.array([[1.]],dtype=np.float64)
    while len(h)<64:
        h=np.block([[h,h],[h,-h]])
    h=h/8
    h=h[rng.permutation(64)]*rng.choice([-1.,1.],size=(64,1))
    return q.astype(np.float32),h.astype(np.float32)


def bind_acc(enc,frame,values,fields,banks,target,noisy):
    # Direct independently typed role recovery and unseen bound-anchor
    # recovery using the matching known partner factors, not labels/targets.
    direct=[]; bound=[]
    for role in range(3):
        x=enc.decode_role(frame,role,values=values)
        score=norm(x[None,:])@banks[role].T
        direct.append(int(np.argmax(score)==target[role]))
    for lane in (3,5,6):
        role=DEPS[lane][0]
        x=enc.unbind(frame,lane,fields,values=values)
        score=norm(x[None,:])@banks[role].T
        bound.append(int(np.argmax(score)==target[role]))
    return float(np.mean(direct)),float(np.mean(bound))


def evaluate(arm,budget,enc,frames,noise_frames,fs,noise_fs,banks,held,q,h):
    codec=SparseEventCodec(levels=1 if arm=="adaptive_binary" else 15,
                           min_per_lane=0 if arm in ("flat_orthogonal_global","fixed_global") else 1)
    isflat=arm=="flat_orthogonal_global"
    keys=np.array([f.values for f in frames]).reshape(len(frames),-1)
    clean=[]; noisy=[]; nmse=[]; dacc=[]; bacc=[]; ndacc=[]; nbacc=[]
    wire=[]; events=[]; pulses=[]; coverage=[]; timings=[]
    for i,(frame,nframe) in enumerate(zip(frames,noise_frames)):
        x=frame.values
        t=time.perf_counter_ns()
        inp=q@x@h if isflat else x
        p=codec.encode_values(inp,budget=budget) if isflat else codec.encode(frame,budget=budget)
        y=p.reconstruct()
        if isflat:
            y=q.T@y@h.T
        timings.append((time.perf_counter_ns()-t)/1000.)
        nmse.append(float(np.sum((x-y)**2,dtype=np.float64)/np.sum(x*x,dtype=np.float64)))
        clean.append(y.ravel())
        d,b=bind_acc(enc,frame,y,tuple(f[i] for f in fs),banks,held[i],False)
        dacc.append(d); bacc.append(b)
        inp=q@nframe.values@h if isflat else nframe.values
        npacket=codec.encode_values(inp,budget=budget) if isflat else codec.encode(nframe,budget=budget)
        ny=npacket.reconstruct()
        if isflat:
            ny=q.T@ny@h.T
        noisy.append(ny.ravel())
        d,b=bind_acc(enc,nframe,ny,tuple(f[i] for f in noise_fs),banks,held[i],True)
        ndacc.append(d); nbacc.append(b)
        wire.append(p.wire_nbytes); events.append(p.events); pulses.append(p.rate_pulses)
        coverage.append(float(p.event_mask.mean()))
    c=norm(np.array(clean,dtype=np.float64))@norm(keys.astype(np.float64)).T
    n=norm(np.array(noisy,dtype=np.float64))@norm(keys.astype(np.float64)).T
    truth=np.arange(len(c))
    no_self=c.copy(); np.fill_diagonal(no_self,-np.inf)
    return {
        "nmse_mean":float(np.mean(nmse)),
        "full_frame_cosine_mean":float(np.mean(c[truth,truth])),
        "false_max_cos_mean":float(np.mean(no_self.max(1))),
        "context_collision_cos_mean":float(np.mean(c[truth,truth^1])),
        "clean_key_recall":float(np.mean(c.argmax(1)==truth)),
        "noise_key_recall":float(np.mean(n.argmax(1)==truth)),
        "direct_role_read":float(np.mean(dacc)),
        "known_partner_binding_read":float(np.mean(bacc)),
        "noisy_direct_role_read":float(np.mean(ndacc)),
        "noisy_known_partner_binding_read":float(np.mean(nbacc)),
        "events_mean":float(np.mean(events)),"wire_bytes_mean":float(np.mean(wire)),
        "rate_pulses_mean":float(np.mean(pulses)),
        "delivered_row_fraction":float(np.mean(coverage)),
        "single_codec_us_median":float(np.median(timings)),
    }


def world(seed,regime,widths):
    rng=np.random.default_rng(seed)
    bins=sources(rng,regime)
    train,held=combos(rng)
    banks=tuple(select(hmt.encode(bins[r],dtype=np.float32),w) for r,w in enumerate(widths))
    banknorm=tuple(norm(x) for x in banks)
    fixed=AGNEncoder(seed+1)
    adaptive=AGNEncoder(seed+1)
    before=adaptive.orientation.copy()
    t=time.perf_counter()
    for i in train:
        frame=adaptive.encode(tuple(banks[r][i[r]] for r in range(3)))
        adaptive.observe(frame)
    train_seconds=time.perf_counter()-t
    freeze=adaptive.orientation.tobytes()
    full=tuple(banks[r][held[:,r]] for r in range(3))
    noised=noisy_fields(rng,bins,held,widths)
    q,h=orthogonal_control(seed)
    rows=[]
    errors=[]
    encoder_times={}
    for name,e in (("fixed",fixed),("adaptive",adaptive)):
        frames=[]; times=[]
        for i in range(len(held)):
            t=time.perf_counter_ns()
            frame=e.encode(tuple(f[i] for f in full))
            times.append((time.perf_counter_ns()-t)/1000.)
            frames.append(frame)
        nframes=[e.encode(tuple(f[i] for f in noised)) for i in range(len(held))]
        encoder_times[name]=float(np.median(times))
        if name=="adaptive":
            for i,frame in enumerate(frames):
                known=tuple(f[i] for f in full)
                for lane,dep in enumerate(DEPS):
                    errors.append(float(np.max(np.abs(e.unbind(frame,lane,known)-known[dep[0]]))))
        arms=("fixed_typed","fixed_global","flat_orthogonal_global") if name=="fixed" else ("adaptive_typed","adaptive_binary")
        for arm in arms:
            for budget in BUDGETS:
                rows.append(dict(seed=seed,regime=regime,layout="/".join(map(str,widths)),arm=arm,budget=budget,
                                 **evaluate(arm,budget,e,frames,nframes,full,noised,banknorm,held,q,h)))
    assert adaptive.orientation.tobytes()==freeze and adaptive.epoch==TRAIN
    audit={"seed":seed,"regime":regime,"layout":"/".join(map(str,widths)),"max_full_inverse_abs_error":max(errors),
           "orientation_change_rms":float(np.mean((adaptive.orientation-before)**2)**.5),
           "parameter_bytes":adaptive.parameter_nbytes,"orientation_state_bytes":adaptive.orientation_nbytes,
           "flat_control_parameter_bytes":q.nbytes+h.nbytes,
           "canonical_source_bytes":sum(widths)*4,"dense_frame_bytes":7*64*4,
           "train_seconds":train_seconds,"single_encode_us_median":encoder_times}
    return rows,audit


def grouped(rows):
    g=defaultdict(list)
    for r in rows:
        g[(r["regime"],r["layout"],r["arm"],r["budget"])].append(r)
    out=[]
    for (regime,layout,arm,budget),v in g.items():
        row=dict(regime=regime,layout=layout,arm=arm,budget=budget,seeds=[r["seed"] for r in v])
        for m in v[0]:
            if m in ("seed","regime","layout","arm","budget"):
                continue
            values=[r[m] for r in v]
            row[m]={"mean":float(np.mean(values)),"std":float(np.std(values,ddof=1)),"per_seed":values}
        out.append(row)
    return out


def main():
    # Validate that the imported HMT is the exact current connector-audited blob.
    raw=Path(hmt.__file__).read_bytes()
    digest=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if digest!=HMT_GIT_BLOB:
        raise RuntimeError(f"HMT source changed from the audited commit: {digest}")
    start=time.perf_counter()
    rows=[]; audits=[]
    for seed in SEEDS:
        for regime in REGIMES:
            for layout in LAYOUTS:
                result,audit=world(seed,regime,layout)
                rows.extend(result); audits.append(audit)
        print("finished",seed,flush=True)
    report={"schema":"agd.geometry.math.v1","source_commit":SOURCE_COMMIT,"hmt_blob_sha1":digest,
            "scope":"Detached math only. Actual HMT source encodes synthetic canonical SDRs, not trained token semantics; no native ticks, spiking physiology, decoder, SLL, HKB, EOS or language claim.",
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.system(),"machine":platform.machine(),"timing":"CPU perf_counter; one BLAS thread"},
            "protocol":{"independent_seeds":list(SEEDS),"symbol_count_each_role":SYMBOLS,"train_combinations":TRAIN,
                        "held_disjoint_combinations":HELD,"held_conflicts":"four distinct contexts per same object/relation pair", "source_layouts":[list(x) for x in LAYOUTS],
                        "regimes":"independent uniform SDR vs 3/5 shared addresses per role/module (anisotropy stress, not natural distribution)",
                        "noise":"replace one of five SDR addresses in each of two random modules of each role (matched draws)",
                        "branch_frame":[7,64],"coordinate_event_budgets":list(BUDGETS),"arms":list(ARMS),
                        "comparison":"same width and event budget within each layout; compact/full not same canonical source width. Flat control is invertible orthogonal lane+coordinate mixing, same width, no branch floor (global magnitude energy oracle). Fixed_global is typed global top-k. Adaptive_binary is one signed pulse level at same event count; graded events have 15 magnitude levels and potentially more physical rate pulses.",
                        "transfer":"retrieve known anchor codebook symbol in an unseen combination by inverse branch geometry, optionally using known partner fields; not acquisition of unknown facts",
                        "learning":"strict train-only causal circular covariance, no held updates; independent source seeds; frozen role keys"},
            "groups":grouped(rows),"world_audits":audits,"wall_seconds":time.perf_counter()-start}
    p=Path(__file__).with_name("geometry_report.json")
    p.write_text(json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    print(p, "groups",len(report["groups"]),"wall seconds",round(report["wall_seconds"],3))


if __name__=="__main__":
    main()
