"""Fixed native learning exposure comparison, no answer label in inference."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.research.cam_ca3_auto_writer import AutoPolicy, auto_owner_sha, auto_writer_trial
from ziwago.research.cam_observation_curriculum import MODES, exposure_plan

DEV = (2309, 2311)
HELD = (2333, 2339, 2341)
GEOMETRIES = ((32, 8), (128, 16))
SCENARIOS = ("iid", "cluster")
NOISE = (0., .1, .2, .4, .7)
RMS = .2
OLD = 8
DISTRACTORS = 8
NOVEL = 8
ACH = .8


def dump(path, result):
    with path.open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0, filename="") as g:
        g.write(json.dumps(result, separators=(",", ":"), allow_nan=False).encode())


def frozen_sha(h):
    return data_sha256([h.w_ca3, h.w_ca3_assoc, h.w_ca3_seq, h.w_ec_dg,
                        h.w_dg_ca3, h.w_in_ec, h.grid_freq, h.grid_phase,
                        h.w_concept, h.concept_salience, h.concept_salience_floor,
                        h.concept_valence, h.w_semantic_graph,
                        h.w_semantic_graph_consolidated, h.concept_word_anchors,
                        h.dg_usage, h.dg_age, h.dg_thresh, h.n_stored, h._rng.get_state(),
                        h.episodes, h.vsa_dht.episodes_vsa])


def bits(x):
    return np.packbits(x.detach().flatten().numpy().astype(np.uint8)).tobytes().hex()


def write(h, samples, source):
    schedule = tuple(data_sha256(torch.from_numpy(x)) for _, x in samples)
    concepts = []
    tick = h.tick_n
    h.reset_ca3_sequence()
    with auto_writer_trial(h, policy=AutoPolicy("native"), schedule=schedule,
                           source_sha256=source, anchor_sha256=auto_owner_sha(h),
                           disposable=True) as receipts:
        for i, x in samples:
            h.reset_ca3_sequence()
            h.step(torch.from_numpy(x), ach=ACH, adenosine=0., learn=True)
            concepts.append((i, h.last_winner_concept_idx))
    h.reset_ca3_sequence()
    assert h.tick_n - tick == len(samples) == len(receipts)
    return [dict(**r, family=i, concept=c) for r, (i, c) in zip(receipts, concepts, strict=True)]


def score(h, panel, anchors):
    bank = np.asarray([a["writer_code"] for a in anchors]) > 0
    cells = [a["concept"] for a in anchors]
    clone = copy.deepcopy(h)
    before = frozen_sha(clone)
    start = clone.tick_n
    results = []
    for label, noise, replicate, x in panel:
        out = clone.step(torch.from_numpy(x), ach=ACH, adenosine=0., learn=False)
        raw = clone._binarize(torch.relu(clone.dg_to_ca3_sparse(out.dg)) * .9) > 0
        complete = out.ca3 > .5
        row = dict(tick=clone.tick_n, raw_bits=bits(raw), ca3_bits=bits(complete),
                   actual_ca3_sha256=data_sha256(out.ca3), concept=clone.last_winner_concept_idx,
                   ec_sha256=data_sha256(out.ec), input_sha256=data_sha256(torch.from_numpy(x)))
        for name, vector in (("raw", raw), ("ca3", complete)):
            overlaps = np.count_nonzero(bank == vector.flatten().numpy(), axis=1)
            order = np.argsort(-overlaps, kind="stable")
            row[name] = [int(order[0]) if overlaps[order[0]] > overlaps[order[1]] else -1,
                         int(overlaps[order[0]]), int(overlaps[order[0]]-overlaps[order[1]])]
        ec = out.ec.flatten()
        sim = clone.w_concept @ (ec / ec.norm().clamp(min=1e-6))
        best = int(sim.argmax())
        assert best == row["concept"]
        ordered = sim.sort(descending=True).values
        row["concept_rank"] = [cells.index(best) if cells.count(best)==1 else -1,
                               float(ordered[0]), float(ordered[0]-ordered[1])]
        row["concept_scores"] = sim.tolist()
        results.append(row)
    assert frozen_sha(clone) == before == frozen_sha(h)
    assert clone.tick_n - start == len(panel)
    return dict(rows=results, start_tick=start, learned_sha256=before, physical_ticks=len(panel))


def fixture(seed, width, n, scenario, source):
    # Independent random streams: train/round order and held observations.
    rng = np.random.default_rng(np.random.SeedSequence([seed, width, n, 142, int(scenario=="cluster")]))
    count = OLD + n + DISTRACTORS + NOVEL
    if scenario == "iid":
        centers = rng.normal(size=(count, width)).astype(np.float32)
    else:
        base = rng.normal(size=(4, width))
        centers = (base[np.arange(count)%4]+.45*rng.normal(size=(count,width))).astype(np.float32)
    directions = rng.normal(size=(4,n,width)).astype(np.float32)
    rounds = tuple(tuple(map(int,rng.permutation(n))) for _ in range(4))
    old_new = [(i, centers[i]) for i in range(OLD+n)]
    interfere = [(i, centers[i]) for i in range(OLD+n, OLD+n+DISTRACTORS)]
    h = Hippocampus(HippocampusCfg(n_ec=width,n_dg=128,n_ca3=128,ca3_steps=6),seed=seed)
    common = write(h, old_new, source)
    # Reserve inputs generated separately, never presented to learning.
    q_rng = np.random.default_rng(np.random.SeedSequence([seed,width,n,14201,int(scenario=="cluster")]))
    ids = list(range(OLD+n)) + list(range(OLD+n+DISTRACTORS,count))
    panel = []
    for noise in NOISE:
        for repeat in range(2):
            for i in q_rng.permutation(ids):
                e = q_rng.normal(size=width)
                q = (centers[i].astype(np.float64)+noise*e*np.sqrt(width)/np.linalg.norm(e)).astype(np.float32)
                panel.append((int(i) if i<OLD+n else -1, noise, repeat, q))
    before = score(h,panel,common)
    arms = {}
    for mode in MODES:
        candidate = copy.deepcopy(h)
        samples = exposure_plan(centers[OLD:OLD+n],directions,rounds, mode=mode,rms=RMS,disposable=True)
        samples = [(i+OLD,x) for i,x in samples]
        exposures = write(candidate,samples,source)
        end = score(candidate,panel,common)
        distract = write(candidate,interfere,source)
        retained = score(candidate,panel,common)
        arms[mode] = dict(exposures=exposures, distractors=distract,
                          post=end, retention=retained, final_tick=candidate.tick_n,
                          n_stored=candidate.n_stored,
                          samples=[dict(family=i,input=x.tolist()) for i,x in samples])
        print(seed,width,scenario,mode, candidate.tick_n, flush=True)
    return dict(seed=seed,width=width,n=n,scenario=scenario,capacity=h.capacity,
                centers=centers.tolist(), directions=directions.tolist(), rounds=rounds,
                anchors=common, baseline=before,
                panel=[dict(label=i,noise=noise,repeat=r,input=x.tolist()) for i,noise,r,x in panel],
                arms=arms)


def records(fixtures, name, stage, channel):
    for f in fixtures:
        rows = (f["baseline"] if stage=="baseline" else f["arms"][name][stage])["rows"]
        for q,r in zip(f["panel"],rows,strict=True):
            rank = r["concept_rank" if channel=="concept" else channel]
            yield q["label"],q["noise"],rank[0],rank[1],rank[2]


def counts(rows, threshold, margin):
    v = dict(correct=0,wrong=0,abstain=0,unknown=0,unknown_abstain=0)
    for label,noise,top,score,gap in rows:
        take=top>=0 and score>=threshold and gap>=margin and gap>0
        key=("unknown" if take else "unknown_abstain") if label<0 else ("correct" if top==label else "wrong") if take else "abstain"
        v[key]+=1
    return v


def calibrate(dev):
    # One common threshold per channel for all arms, both stages.
    policies={}
    for channel,th,mg in (("ca3",(64,80,96,104,112,120,128,129),(1,4,8,12,16,24)),
                          ("concept",(.3,.5,.65,.75,.85,.95,1.,100.),(.01,.03,.05,.1,.2,.3))):
        rows=[r for mode in MODES for stage in ("post","retention") for r in records(dev,mode,stage,channel)]
        grid=[dict(threshold=t,margin=m,**counts(rows,t,m)) for t in th for m in mg]
        best=max((r for r in grid if not r["wrong"] and not r["unknown"]),
                 key=lambda r:(r["correct"],r["threshold"],r["margin"]))
        policies[channel]=dict(best=best,grid=grid)
    return policies


def summarize(held,policies):
    report=[]
    for name in MODES:
        for stage in ("post","retention"):
            for channel in ("raw","ca3","concept"):
                rs=list(records(held,name,stage,channel))
                for group,select in (("old",lambda x:0<=x<OLD),("new",lambda x:x>=OLD),("novel",lambda x:x<0)):
                    rows=[r for r in rs if select(r[0])]
                    for noise in (None,*NOISE):
                        subset=[r for r in rows if noise is None or r[1]==noise]
                        p=policies.get(channel,policies["ca3"])["best"]
                        report.append(dict(mode=name,stage=stage,channel=channel,group=group,noise=noise,
                            n=len(subset),unguarded=counts(subset,-100,0),guarded=counts(subset,p["threshold"],p["margin"])))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dev",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists() or args.dev.exists():parser.error("New outputs required")
    source=runtime_source_sha256()
    def acquire(seeds):
        return [fixture(s,w,n,c,source) for s in seeds for w,n in GEOMETRIES for c in SCENARIOS]
    dev=acquire(DEV)
    policies=calibrate(dev)
    dump(args.dev,dict(source_sha256=source,development=dev,policies=policies))
    print("LOCKED",{k:v["best"] for k,v in policies.items()},flush=True)
    held=acquire(HELD)
    assert runtime_source_sha256()==source
    result=dict(status="NATIVE_BUDGET_MATCHED_OBSERVATION_CURRICULUM_DIAGNOSTIC",source_sha256=source,
                development_seeds=DEV,held_seeds=HELD,
                dev_sha256=hashlib.sha256(args.dev.read_bytes()).hexdigest(),
                policies=policies,held=held,summary=summarize(held,policies),
                G3_tested=False,release_permitted=False)
    dump(args.out,result)
    for row in result["summary"]:
        if row["noise"] is None:print(row,flush=True)


if __name__=="__main__":
    main()
