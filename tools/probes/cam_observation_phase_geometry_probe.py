"""Fresh-seed phase-stable geodesic curriculum, equal raw distance and ticks.

Only known native frozen EC encoder and TRAIN centers enter the schedule.
No held labels, live policy, or weight changes outside native step.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import runtime_source_sha256
from tools.probes.cam_observation_curriculum_probe import (
    OLD, DISTRACTORS, NOVEL, RMS, NOISE, GEOMETRIES, SCENARIOS, write, score, dump,
    records, counts,
)

MODES=("clean_repeat","sphere_independent","sphere_antithetic","low_phase_independent","low_phase_antithetic")
SEEDS=(2371,2377,2383)


def geodesic_directions(center, phase_map, directions, *, low, antithetic, rms=.2):
    """Four norm-preserving observations at the same Euclidean raw distance.

    A is the linear map from RMS-normalized inputs to unwrapped grid phase.
    The analytic tangent basis excludes the radial zero singular direction.
    Select the lowest quartile of its singular subspace (never based on held
    evaluations). Opposite tangents cancel first-order displacement.
    """
    if (type(low) is not bool or type(antithetic) is not bool
        or type(rms) not in (int,float) or not math.isfinite(rms) or not 0<rms<=1
        or type(center) is not np.ndarray or center.dtype!=np.float32 or center.ndim!=1
        or not 8<=len(center)<=256 or type(phase_map) is not np.ndarray
        or phase_map.shape!=(len(center),len(center)) or type(directions) is not np.ndarray
        or directions.shape!=(4,len(center))
        or not all(np.isfinite(a).all() for a in (center,phase_map,directions))):
        raise ValueError("Bounded finite training geometry required")
    x=center.astype(np.float64);d=len(x);radius=np.linalg.norm(x)
    distance=rms*math.sqrt(d)
    if radius<=distance or np.max(np.abs(x))>100 or np.max(np.abs(phase_map))>100:
        raise ValueError("Perturbation outside bounded observation sphere")
    u=x/radius
    e=np.eye(d)[:,0]
    v=u-e
    house=np.eye(d) if np.linalg.norm(v)<1e-14 else np.eye(d)-2*np.outer(v,v)/(v@v)
    B=house[:,1:]
    if low:
        _,sv,Vt=np.linalg.svd(phase_map.astype(np.float64)@B,full_matrices=False)
        B=B@Vt[-max(2,(d-1)//4):].T
    cos=1-distance**2/(2*radius**2)
    sin=math.sqrt(max(0.,1-cos*cos))
    output=[]
    for i in range(4):
        z=B@(B.T@directions[i//2 if antithetic else i].astype(np.float64))
        norm=np.linalg.norm(z)
        if norm<1e-10:raise ValueError("No accessible finite tangent")
        z/=norm
        if antithetic and i%2:z=-z
        output.append((radius*(cos*u+sin*z)).astype(np.float32))
    return np.stack(output)


def fixture(seed,width,n,scenario,source):
    rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14202,int(scenario=="cluster")]))
    count=OLD+n+DISTRACTORS+NOVEL
    if scenario=="iid":
        centers=rng.normal(size=(count,width)).astype(np.float32)
    else:
        base=rng.normal(size=(4,width))
        centers=(base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    directions=rng.normal(size=(4,n,width)).astype(np.float32)
    rounds=tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    h=Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    common=write(h,[(i,centers[i]) for i in range(OLD+n)],source)
    A=h.grid_freq.double().numpy()[:,None]*h.w_in_ec.double().numpy()
    # Independent held stream, not passed to geodesic_directions.
    q_rng=np.random.default_rng(np.random.SeedSequence([seed,width,n,14203,int(scenario=="cluster")]))
    ids=list(range(OLD+n))+list(range(OLD+n+DISTRACTORS,count))
    panel=[]
    for noise in NOISE:
        for repeat in range(2):
            for i in q_rng.permutation(ids):
                e=q_rng.normal(size=width)
                q=(centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1,noise,repeat,q))
    before=score(h,panel,common)
    arms={}
    for mode in MODES:
        candidate=copy.deepcopy(h)
        all_samples=[]
        for i in range(n):
            x=centers[OLD+i]
            all_samples.append(np.repeat(x[None,:],4,axis=0) if mode=="clean_repeat" else geodesic_directions(
                x,A,directions[:,i],low=mode.startswith("low"),antithetic=mode.endswith("antithetic"),rms=RMS))
        samples=[(OLD+i,all_samples[i][r]) for r,order in enumerate(rounds) for i in order]
        exposures=write(candidate,samples,source)
        end=score(candidate,panel,common)
        distract=write(candidate,[(i,centers[i]) for i in range(OLD+n,OLD+n+DISTRACTORS)],source)
        retained=score(candidate,panel,common)
        geometry=[]
        for i,y in samples:
            x=centers[i].astype(np.float64);z=y.astype(np.float64)
            phase=A@(z/np.sqrt(np.mean(z*z))-x/np.sqrt(np.mean(x*x)))
            a=h.encode_ec(torch.from_numpy(centers[i][None,:])).flatten().double()
            b=h.encode_ec(torch.from_numpy(y[None,:])).flatten().double()
            geometry.append(dict(raw_rms=float(np.linalg.norm(z-x)/math.sqrt(width)),
                rms_error=float(abs(np.linalg.norm(z)-np.linalg.norm(x))/math.sqrt(width)),
                phase_rms=float(np.linalg.norm(phase)/math.sqrt(width)),
                ec_cos=float(torch.dot(a,b)/(a.norm()*b.norm()))))
        arms[mode]=dict(exposures=exposures,distractors=distract,post=end,retention=retained,
                        final_tick=candidate.tick_n,n_stored=candidate.n_stored,
                        samples=[dict(family=i,input=x.tolist()) for i,x in samples],geometry=geometry)
        print(seed,width,scenario,mode,flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=h.capacity,
                centers=centers.tolist(),directions=directions.tolist(),rounds=rounds,phase_map=A.tolist(),
                anchors=common,baseline=before,panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],
                arms=arms)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior-dev",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():p.error("New output required")
    source=runtime_source_sha256()
    with gzip.open(args.prior_dev,"rt") as s:prior=json.load(s)
    assert source==prior["source_sha256"]
    policies=prior["policies"]
    print("LOCKED PRIOR DEV",{k:v["best"] for k,v in policies.items()},flush=True)
    held=[fixture(s,w,n,c,source) for s in SEEDS for w,n in GEOMETRIES for c in SCENARIOS]
    assert runtime_source_sha256()==source
    summary=[]
    for mode in MODES:
        for stage in ("post","retention"):
            for channel in ("raw","ca3","concept"):
                rs=list(records(held,mode,stage,channel))
                for group,select in (("old",lambda x:0<=x<8),("new",lambda x:x>=8),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        policy=policies.get(channel,policies["ca3"])["best"]
                        summary.append(dict(mode=mode,stage=stage,channel=channel,group=group,noise=noise,n=len(subset),
                            unguarded=counts(subset,-100,0),guarded=counts(subset,policy["threshold"],policy["margin"])))
    result=dict(status="NATIVE_PHASE_STABLE_GEODESIC_CURRICULUM_DIAGNOSTIC",source_sha256=source,
                prior_dev_sha256=hashlib.sha256(args.prior_dev.read_bytes()).hexdigest(),held_seeds=SEEDS,
                policies=policies,held=held,summary=summary,G3_tested=False,release_permitted=False)
    dump(args.out,result)
    for r in summary:
        if r["noise"] is None:print(r,flush=True)

if __name__=="__main__":main()
