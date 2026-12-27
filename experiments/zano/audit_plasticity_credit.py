"""Wave46 preregistered synthetic native learning experiment.

Fixed cue associations; delayed, identical signed population teaching vector
for every condition. Held-out perturbations of familiar cues (not language
or zero-shot generalization). Two sequential tasks include conflicting shared
cues to measure stability/plasticity, and independent cues for transfer.
No reward/target supplied to temporal router before the reward tick.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
from plasticity_credit import MODES, CreditPolicy
from native_plasticity_credit import NativeCreditSession, NATIVE_SOURCE_SHA256

SEEDS = (4601, 4607, 4613, 4621, 4637, 4643)
REGIMES = ("short_neutral", "long_neutral", "long_reliable", "long_inverted")
N, Z, K = 24, 2, 4
CLASSES = (16,17,18,19)
TASKS = (tuple(range(6)), tuple(range(3,9)))
EPISODES = 36
CHECKPOINTS = (0,12,24,36)
POLICY = CreditPolicy()


def make_owner(seed):
    o = CorticalSynapticMesh(Z,N,seed=seed,connections_per_source=K,
                            learning_rate=.035,base_retention=.70)
    # Controlled opportunity: all cue and distractor rows can reach any class.
    # Other sparse rows and recurrent pathways retain actual native topology.
    o.zone_targets[:,:16] = torch.tensor(CLASSES).view(1,1,K)
    return o


def schedule(seed, regime):
    rng = np.random.default_rng(seed)
    labels = [{cue: int(rng.integers(K)) for cue in TASKS[0]},
              {cue: int(rng.integers(K)) for cue in TASKS[1]}]
    for cue in set(TASKS[0]) & set(TASKS[1]):
        labels[1][cue] = (labels[0][cue]+int(rng.integers(1,K))) % K
    episodes = []
    for task,cues in enumerate(TASKS):
        for _ in range(EPISODES//len(cues)):
            for cue in rng.permutation(cues):
                d = int(rng.integers(2,5) if regime=="short_neutral" else rng.integers(10,15))
                distractions = [(int(rng.integers(Z)),int(rng.integers(9,16)),
                                 float(rng.uniform(.35,.85))) if rng.random()<.65 else None
                                for _ in range(d)]
                episodes.append(dict(task=task,cue=int(cue),target=labels[task][int(cue)],
                    amp=float(rng.uniform(.8,1.2)), distractions=distractions,
                    da=float(rng.uniform(.2,.8)),nmda=float(rng.uniform(.6,1.6))))
    return labels, episodes


def chemical(tick,regime,cue_tick,zone,da,nmda):
    state = torch.tensor([[.95,.015,.1],[.95,.015,.1]],dtype=torch.float32)
    if regime in ("long_reliable","long_inverted"):
        # External synthetic reliability conditions, not learned physiology.
        low = (not cue_tick) if regime=="long_reliable" else cue_tick
        if low: state[zone] = torch.tensor([.40,.25,.8])
    return MeshChemicalSnapshot(tick,"awake",{"ach":.6,"p_release":1.,
                                "da_phasic":da,"nmda_gain":nmda},state)


def train_episode(s, ep, regime):
    s.reset_episode()
    w = torch.ones(Z)
    sp = torch.zeros(Z,1,N)
    sp[0,0,ep["cue"]] = ep["amp"]
    c = chemical(s.next_tick,regime,True,0,ep["da"],ep["nmda"])
    s.step(sp,w,c)
    for d in ep["distractions"]:
        sp.zero_()
        zone = 0 if d is None else d[0]
        if d is not None: sp[d[0],0,d[1]] = d[2]
        c = chemical(s.next_tick,regime,False,zone,ep["da"],ep["nmda"])
        s.step(sp,w,c)
    # Same exogenous target and signed credit, revealed at reward only.
    credit = torch.zeros(N)
    credit[list(CLASSES)] = -1./(K-1)
    credit[CLASSES[ep["target"]]] = 1.
    return s.reward(credit,c.plasticity_at(c.tick_id))


def eval_mesh(s, labels, seed):
    # Fresh independent eval state, neutral chemical conditions for all.
    # Three held-out jitters per cue. Recurrent probe is 3 silent ticks later.
    o = s.snapshot()
    rng = np.random.default_rng(seed+300_000)
    out = {}
    groups = {"A":(0,TASKS[0]),"B":(1,TASKS[1]),
              "A_shared":(0,(3,4,5)),"A_unique":(0,(0,1,2)),
              "B_shared":(1,(3,4,5)),"B_unique":(1,(6,7,8))}
    # Evaluate each distinct cue/jitter once; both task labels score the same
    # actual population pattern on conflicting cues. Subsets reuse these
    # exact probes rather than drawing a second set of evaluation examples.
    probes = {}
    for cue in sorted(set(TASKS[0]) | set(TASKS[1])):
        probes[cue] = []
        for _ in range(3):
            o.population_state.zero_()
            o.eligibility.zero_()
            o.recurrent_eligibility.zero_()
            sp = torch.zeros(Z,1,N)
            sp[0,0,cue] = float(rng.uniform(.65,1.35))
            sp[1,0,int(rng.integers(9,16))] = float(rng.uniform(0.,.12))
            vals = []
            for t in range(4):
                tick = o.last_tick_id+1
                frame = o.integrate(sp,torch.ones(Z),
                    chemical(tick,"short_neutral",False,0,.5,1.),tick)
                if t in (0,3):
                    vals.append(frame.activity[0,list(CLASSES)].numpy().copy())
                sp.zero_()
            probes[cue].append(vals)
    for group,(task,cues) in groups.items():
        scores = []
        for cue in cues:
            target = labels[task][cue]
            for vals in probes[cue]:
                sample = []
                for x in vals:
                    margin = float(x[target]-np.max(np.delete(x,target)))
                    # Fractional accuracy for exact ties, no class-order bias.
                    acc = float(x[target]==x.max())/int(np.count_nonzero(x==x.max()))
                    sample.extend((margin,acc))
                scores.append(sample)
        x = np.asarray(scores)
        out[group] = dict(zip(("cue_margin","cue_accuracy","recurrent_margin",
                               "recurrent_accuracy"),map(float,x.mean(0))))
    for measure in out["A"]:
        for task in ("A","B"):
            assert abs(out[task][measure] -
                       .5*(out[task+"_shared"][measure]+out[task+"_unique"][measure])) < 1e-12
    return out


def experiment(seed, regime, mode, labels, episodes):
    start = perf_counter_ns()
    s = NativeCreditSession(make_owner(seed),mode,POLICY)
    points = {"0":eval_mesh(s,labels,seed)}
    receipts = []
    for i,ep in enumerate(episodes,1):
        r = train_episode(s,ep,regime)
        if mode!="native_raw":
            assert r.proposed_mass <= POLICY.budget*(1+1e-10)
            assert r.scale <= POLICY.max_scale
        receipts.append(asdict(r))
        if i%12==0: points[str(i)] = eval_mesh(s,labels,seed)
    assert s.next_tick == sum(1+len(ep["distractions"]) for ep in episodes)
    owner = s.snapshot()
    assert owner.total_updates <= len(episodes)
    totals = {k:sum(r[k] for r in receipts) for k in (
        "raw_mass","routed_mass","proposed_mass","actual_l1","recurrent_l1",
        "opposed_mass","suppressed_mass","routing_ns","native_learn_ns")}
    totals.update(budget_utilization=totals["proposed_mass"]/(len(episodes)*POLICY.budget),
                  native_integrate_ns=s.native_integrate_ns,
                  all_observation_and_reward_routing_ns=s.routing_ns,
                  elapsed_with_eval_ns=perf_counter_ns()-start,
                  retained_router_array_bytes=s.router.retained_bytes,
                  logical_ticks=s.next_tick, native_updates=owner.total_updates)
    # All rows are normalized / fixed support on each update (adapter checks).
    assert owner.total_steps==s.next_tick
    metrics = {}
    for typ in ("cue","recurrent"):
        for measure in ("margin","accuracy"):
            key = typ+"_"+measure
            metrics["A_end_"+key] = points["36"]["A"][key]
            metrics["B_end_"+key] = points["72"]["B"][key]
            for group in ("A","A_unique","A_shared"):
                metrics[group+"_retained_"+key] = points["72"][group][key]
                metrics[group+"_forgetting_"+key] = points["36"][group][key]-points["72"][group][key]
            metrics["B_shared_end_"+key] = points["72"]["B_shared"][key]
            metrics["B_unique_end_"+key] = points["72"]["B_unique"][key]
            metrics["A_curve_"+key] = statistics.mean(points[str(j)]["A"][key] for j in (12,24,36))
            metrics["B_curve_"+key] = statistics.mean(points[str(j)]["B"][key] for j in (48,60,72))
    # Descriptive learning benefit per cumulative proposal/actual movement.
    # This is not a FLOP, ATP or wall-time efficiency measure.
    total_margin_gain = (points["36"]["A"]["cue_margin"]-points["0"]["A"]["cue_margin"]
                         + points["72"]["B"]["cue_margin"]-points["36"]["B"]["cue_margin"])
    metrics["cue_margin_gain_per_proposal_l1"] = total_margin_gain/max(totals["proposed_mass"],1e-12)
    metrics["cue_margin_gain_per_actual_l1"] = total_margin_gain/max(totals["actual_l1"],1e-12)
    return dict(seed=seed,regime=regime,mode=mode,points=points,metrics=metrics,
                totals=totals,receipts=receipts)


def summarize(rows):
    out = {}
    for regime in REGIMES:
        groups = {mode:[r for r in rows if r["mode"]==mode and r["regime"]==regime]
                  for mode in MODES}
        if not groups["native_budget"]: continue
        out[regime] = {}
        for mode,rs in groups.items():
            baseline = groups["native_budget"]
            result = {}
            for key in rs[0]["metrics"]:
                x = [r["metrics"][key] for r in rs]
                diff = [a-b["metrics"][key] for a,b in zip(x,baseline)]
                result[key] = dict(mean=statistics.mean(x), paired_mean=statistics.mean(diff),
                                   paired_min=min(diff),paired_max=max(diff),
                                   paired_positive=sum(v>0 for v in diff),
                                   paired_negative=sum(v<0 for v in diff))
            out[regime][mode] = dict(metrics=result,
                mean_totals={key:statistics.mean(r["totals"][key] for r in rs)
                             for key in rs[0]["totals"]})
    return out


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    # Smoke is a separate development invocation, never used for CI evidence.
    smoke = "--smoke" in sys.argv
    rows, fixtures = [], []
    for regime in REGIMES[:1] if smoke else REGIMES:
        for seed in SEEDS[:1] if smoke else SEEDS:
            labels, eps = schedule(seed,regime)
            fixtures.append(dict(seed=seed,regime=regime,labels=labels,episodes=eps,
                                 sha256=hashlib.sha256(json.dumps(eps,sort_keys=True).encode()).hexdigest()))
            for mode in MODES:
                rows.append(experiment(seed,regime,mode,labels,eps))
    print(json.dumps(dict(protocol="wave46-native-delayed-supervised-v1",smoke=smoke,
        native_source=NATIVE_SOURCE_SHA256,torch=torch.__version__,numpy=np.__version__,
        platform=platform.platform(),cpu_threads=torch.get_num_threads(),
        seeds=list(SEEDS[:1] if smoke else SEEDS),modes=MODES,policy=asdict(POLICY),
        episodes_per_task=EPISODES,fixtures=fixtures,rows=rows,summary=summarize(rows)),
        allow_nan=False,indent=2))


if __name__=="__main__":
    main()
