"""Detached W46/47 actual native learning with exact matched represented drift.

Not a live learner: episodic fixture owners, externally provided teaching and
load, and an explicitly paired experimental *post-native* L1 settlement.
No user checkpoint/owner, hidden task ID, or evaluation data enters training.
"""
from collections import OrderedDict, Counter
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from random import Random
from time import perf_counter_ns

import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.core.predictive_plasticity_budget import reserve
from .delayed_credit import _f, _l1, _guard, _trial
from .matched_metaplasticity import Selector, RemapBook, Consensus

GRID = 1 << 20   # exact FP32 normalized two-contact rows
PRICE = 32.     # artificial dimensionless budget, not physical energy
L1_CAP = .02
MODES = ("native_budget", "history", "dual", "history_chemical", "dual_chemical",
         "dual_chemical_sham", "reverse", "random_teacher", "cue_cut", "zero", "trace_off")
MATCH = MODES[:-2]
META_MODES=("history_protected", "history_soft", "history_remap",
            "adaptive_no_protection", "adaptive_full")
REGIMES = ("reliable", "inverted", "switching", "noisy_switching")


@dataclass(frozen=True)
class Visit:
    cue: int
    zone: int
    label: int
    teaching: int
    random_teaching: int
    delay: int
    reliable: bool
    amplitude: float
    distractors: tuple


@dataclass(frozen=True)
class Anchor:
    zone:int
    source:int
    amplitude:float
    initial_atp:tuple
    first_activity:tuple

    @property
    def key(self):
        return self.zone,self.source


def _schedule(seed, regime, repeats):
    rng = Random(seed+8401)
    noise = Random(seed+9421)
    random_teacher = Random(seed+82321)
    label_rng=Random(seed+12381)
    a=[0,0,0,1,1,1]; label_rng.shuffle(a)
    first=dict(zip(range(2,8),a))
    shared={cue:1-first[cue] for cue in (2,3,4)}
    # Explicitly conflicting shared cues, exactly balanced labels per task.
    unique=[1]*(3-sum(shared.values()))+[0]*sum(shared.values())
    label_rng.shuffle(unique)
    labels=(first,{**shared,**dict(zip((8,9,10),unique))})
    visits=[]
    idx=0
    for task in range(2):
        for cycle in range(repeats):
            cues=list(labels[task]); rng.shuffle(cues)
            for cue in cues:
                zone=(cycle+cue+seed)%2
                delay=(10,14,18)[rng.randrange(3)]
                reliable = regime=="reliable" or (regime in ("switching","noisy_switching")
                                                   and (idx//12)%2==0)
                if regime in ("switching","noisy_switching") and idx%12 in (8,9):
                    delay=4
                target=labels[task][cue]
                supplied = 1-target if regime=="noisy_switching" and noise.random()<.15 else target
                random_target=random_teacher.randrange(2)
                # Cue occurs at offset0. Late independent distractors.
                # Same underlying visit in switching/noisy arms.
                distractors=((delay-2, rng.randrange(11,15), .8+rng.random()*.25),
                             (delay, rng.randrange(11,15), .8+rng.random()*.25))
                visits.append(Visit(cue,zone,target,supplied,random_target,delay,reliable,
                                    .95+rng.random()*.3,distractors))
                idx+=1
    return labels,visits


def _owner(seed):
    o=CorticalSynapticMesh(2,18,seed=seed,connections_per_source=2,
                         learning_rate=.005,base_retention=.70)
    # This fixture deliberately provides each cue/distractor row access to
    # both class destinations. No guarantee about real organism topology.
    o.zone_targets[...,0]=0
    o.zone_targets[...,1]=1
    return o


def _body(zone, reliable):
    body=OrganismPhysiology(2)
    high=zone if reliable else 1-zone
    body.zone_atp.fill_(.45)
    body.zone_atp[high]=.9
    body.zone_ado.zero_()
    body.s.lactate=float(body.zone_atp.mean())
    return body


def _tick(mesh,body,spikes):
    # External fixture loads identical for all arms; not measured whole
    # organism metabolic demand. Genuine owner computes ATP/ADO dynamics.
    body.advance(spikes.abs().mean((1,2)).double(), dt_ms=1.)
    g=body.bundle()
    if body.phase!="awake":
        raise ValueError("fixture exited awake state")
    state=torch.stack((body.zone_atp,body.zone_ado,body.zone_load),dim=1).float()
    chemistry=MeshChemicalSnapshot(body.tick,body.phase,g,state)
    frame=mesh.integrate(spikes,torch.ones(2),chemistry,body.tick,
                         capture_eligibility=True)
    return frame,chemistry


def _observe(template,weights,v,*,cut=False):
    # Fresh episodic owners; only private accepted learned weights carry
    # across visits. Reset energy is a controlled intervention, not
    # indefinite physiology or free physical energy in a real organism.
    mesh=deepcopy(template)
    mesh.zone_connection_weights.copy_(weights)
    body=_body(v.zone,v.reliable)
    latest=(torch.zeros_like(mesh.eligibility),torch.zeros_like(mesh.recurrent_eligibility))
    history=tuple(torch.zeros_like(x) for x in latest)
    history_g=tuple(torch.zeros_like(x) for x in latest)
    fast=tuple(torch.zeros_like(x) for x in latest)
    slow=tuple(torch.zeros_like(x) for x in latest)
    fast_g=tuple(torch.zeros_like(x) for x in latest)
    slow_g=tuple(torch.zeros_like(x) for x in latest)
    fast_sham=tuple(torch.zeros_like(x) for x in latest)
    slow_sham=tuple(torch.zeros_like(x) for x in latest)
    forecast=[0.,0.]
    observed=[0.,0.]
    first_gain=None
    anchor=None
    initial_atp=tuple(body.zone_atp.tolist())
    late_gain_sum=0.
    late_spike_mass=0.
    for t in range(v.delay+1):
        spikes=torch.zeros(2,1,18)
        if t==0 and not cut:
            spikes[v.zone,0,v.cue]=v.amplitude
        for dt,src,amp in v.distractors:
            if dt==t:
                spikes[1-v.zone,0,src]=amp
        frame,c=_tick(mesh,body,spikes)
        if t==0:
            active=(spikes[:,0]>0).nonzero()
            if len(active)==1:
                q,j=map(int,active[0].tolist())
                first_gain=float(frame.local_chemical_gain[q])
                anchor=Anchor(q,j,float(spikes[q,0,j]),initial_atp,
                              tuple(frame.activity[0,:2].tolist()))
            else:
                first_gain=float(frame.local_chemical_gain.mean())
        else:
            mass=spikes.sum((1,2))
            late_gain_sum+=float((frame.local_chemical_gain*mass).sum())
            late_spike_mass+=float(mass.sum())
        current=(frame.zonal_eligibility,frame.recurrent_eligibility)
        for i,x in enumerate(current):
            residual=(x-latest[i]*.85).clamp_min(0.)
            # Only observable rounded trace residual; saturation hidden.
            gain=.15+.85*frame.local_chemical_gain[:,None,None] if i==0 else 1.
            fast[i].mul_(.85).add_(residual)
            slow[i].mul_(.975).add_(residual)
            fast_g[i].mul_(.85).add_(residual*gain)
            slow_g[i].mul_(.975).add_(residual*gain)
            wrong_gain=.15+.85*frame.local_chemical_gain.flip(0)[:,None,None] if i==0 else 1.
            fast_sham[i].mul_(.85).add_(residual*wrong_gain)
            slow_sham[i].mul_(.975).add_(residual*wrong_gain)
            history[i].add_((x-history[i])/(t+1))
            history_g[i].add_((fast_g[i]-history_g[i])/(t+1))
            latest[i].copy_(x)
            observed[i]+=float(residual.sum())
        if t<v.delay:
            forecast=[reserve(p,float(x/(1+x))) for p,x in zip(forecast,body.zone_load)]
    traces={"native_budget":latest,"history":history,
            "dual":tuple(.2*f+.8*s for f,s in zip(fast,slow)),
            "history_chemical":history_g,
            "dual_chemical":tuple(.2*f+.8*s for f,s in zip(fast_g,slow_g)),
            "dual_chemical_sham":tuple(.2*f+.8*s for f,s in zip(fast_sham,slow_sham)),
            "trace_off":tuple(torch.zeros_like(x) for x in latest)}
    return mesh,body,c.plasticity_at(mesh.last_tick_id),traces,forecast,observed,{
        "first_gain":first_gain,
        "late_gain":late_gain_sum/max(late_spike_mass,1e-12),"ticks":v.delay+1},anchor


def _apportion(capacities, target):
    """Integer largest remainder; deterministic, no rounding drift."""
    if type(target) is not int or target<0 or any(type(c) is not int or c<0 for c in capacities):
        raise ValueError("integer mass")
    total=sum(capacities)
    if target>total:
        raise ValueError("insufficient mass")
    if target==total:
        return list(capacities)
    if target==0:
        return [0]*len(capacities)
    q,r=zip(*(divmod(c*target,total) for c in capacities))
    out=list(q)
    remaining=target-sum(out)
    order=sorted(range(len(out)), key=lambda k:(-r[k],k))
    for k in order[:remaining]:
        out[k]+=1
    assert sum(out)==target and all(x<=c for x,c in zip(out,capacities))
    return out


def _price_debit(energy, cost):
    remaining=_f(energy)-cost
    if remaining<0:
        raise ValueError("insufficient actual ATP")
    rounded=float(remaining)
    if _f(rounded)>remaining:
        rounded=math.nextafter(rounded,0.)
    return rounded,_f(energy)-_f(rounded)


def _capacity(before,projected,body,forecast):
    """Footprint exactly on FP32 grid, no movement past either native slot."""
    if not torch.equal(before>0,projected>0):
        raise AssertionError("support changed")
    rows=[]; signs=[]; raw_caps=[]; zone_limits=[]
    unit_cost=_f(PRICE)*Fraction(2,GRID)
    for z,energy in enumerate(body.zone_atp.tolist()):
        if body.phase!="awake" or body.f_mod()<=0:
            limit=Fraction(0)
        else:
            limit=max(Fraction(0),_f(energy)-max(_f(body.cfg.theta_energy),
                        _f(.5)*_f(forecast[z])))
        zone_limits.append(limit)
        capacity=int(limit//unit_cost)
        # Conservatively account for stored FP64 debit rounding as well.
        while capacity>0 and _price_debit(energy,unit_cost*capacity)[1]>limit:
            capacity-=1
        zone_caps=[]; zone_signs=[]
        for a,b in zip(before[z].tolist(),projected[z].tolist()):
            p=_f(a[0])*GRID
            if p.denominator!=1 or _f(a[0])+_f(a[1])!=1:
                raise AssertionError("non-grid normalized source")
            d0=_f(b[0])-_f(a[0]); d1=_f(a[1])-_f(b[1])
            sign=1 if d0>0 and d1>0 else -1 if d0<0 and d1<0 else 0
            raw=int(min(abs(d0),abs(d1))*GRID) if sign else 0
            raw=min(raw,int(p)-1 if sign<0 else GRID-int(p)-1)
            zone_caps.append(raw)
            zone_signs.append(sign)
        raw_caps.extend(zone_caps)
        rows.extend(_apportion(zone_caps,min(sum(zone_caps),capacity)))
        signs.extend(zone_signs)
    return rows, signs, raw_caps, zone_limits


def _settle(mesh,body,caps,signs,limits,target):
    # Matching is an experimental intervention layered *after* learning;
    # neither the native owner nor the controller sees other arms' weights.
    assigned=_apportion(caps,target)
    before=mesh.zone_connection_weights
    paid=deepcopy(mesh)
    settled_body=deepcopy(body)
    cost_total=Fraction(0); debit_total=Fraction(0)
    changed=[]; zone_reports=[]
    n=mesh.n_population
    for z,energy in enumerate(body.zone_atp.tolist()):
        zone_moves=assigned[z*n:(z+1)*n]
        for j,q in enumerate(zone_moves):
            if q:
                current=int(_f(before[z,j,0])*GRID)
                k=current+q*signs[z*n+j]
                assert 0<k<GRID
                paid.zone_connection_weights[z,j,0]=k/GRID
                paid.zone_connection_weights[z,j,1]=(GRID-k)/GRID
                changed.append((z,j))
        movement=_l1(before[z],paid.zone_connection_weights[z])
        assert movement==Fraction(2*sum(zone_moves),GRID)
        cost=_f(PRICE)*movement
        remaining,debit=_price_debit(energy,cost)
        settled_body.zone_atp[z]=remaining
        actual=_f(energy)-_f(settled_body.zone_atp[z])
        assert cost<=actual==debit<=limits[z]
        cost_total+=cost; debit_total+=actual
        zone_reports.append({"zone":z,"quanta":sum(zone_moves),"before":energy,
                             "after":remaining,"cost":float(cost),"debit":float(actual),
                             "limit":float(limits[z])})
    settled_body.s.lactate=float(settled_body.zone_atp.mean())
    settled_body._validate_owned_state()
    assert _l1(before,paid.zone_connection_weights)==Fraction(2*target,GRID)
    assert cost_total==_f(PRICE)*Fraction(2*target,GRID)
    assert torch.equal(paid.recurrent_connection_weights,mesh.recurrent_connection_weights)
    assert torch.equal(before>0,paid.zone_connection_weights>0)
    assert bool((paid.zone_connection_weights.sum(-1)==1.).all())
    return paid.zone_connection_weights,{"matched_quanta":target,
        "actual_l1":float(Fraction(2*target,GRID)),"cost":float(cost_total),
        "disposable_atp_debit":float(debit_total),"changed_rows":len(changed),
        "zones":zone_reports}


def _credit(label):
    x=torch.zeros(18)
    if label is not None:
        x[label]=.6
        x[1-label]=-.6
    return x


def _eval_pattern(template,weights,cue,zone,amp,distractor,damp,reliable):
    mesh=deepcopy(template)
    mesh.zone_connection_weights.copy_(weights)
    body=_body(zone,reliable)
    spikes=torch.zeros(2,1,18)
    spikes[zone,0,cue]=amp
    spikes[zone,0,distractor]=damp
    frame,_=_tick(mesh,body,spikes)
    first=frame.activity[0,:2].tolist()
    for _ in range(3):
        frame,_=_tick(mesh,body,torch.zeros_like(spikes))
    later=frame.activity[0,:2].tolist()
    return first,later


def _eval_cases(seed,labels,count=8):
    rng=Random(seed+613123)
    cases=[]
    for cue in sorted(set(labels[0])|set(labels[1])):
        for j in range(count):
            # Two independent families: seen distractor/new combinations
            # and untrained distractor rows. Balance each zone/chemistry.
            novel=j%2==1
            cases.append((cue,(j//2)%2,.85+rng.random()*.45,
                         rng.randrange(15,18) if novel else rng.randrange(11,15),
                         .15+rng.random()*.35,(j//4)%2==0,novel))
    return tuple(cases)


def _evaluation(template,weights,labels,cases):
    totals={}
    shared=set(labels[0])&set(labels[1])
    for cue,zone,amp,distractor,damp,reliable,novel in cases:
        patterns=_eval_pattern(template,weights,cue,zone,amp,distractor,damp,reliable)
        for task,mapping in enumerate(labels):
            if cue not in mapping:
                continue
            label=mapping[cue]
            for horizon,(a,b) in enumerate(patterns):
                values=(a,b)
                margin=(values[label]-values[1-label])/max(a+b,1e-12)
                for subset in ("all","shared" if cue in shared else "unique",
                               "fresh_distractor" if novel else "seen_distractor"):
                    k=f"{task}:{horizon*3}:{subset}"
                    t=totals.setdefault(k,[0,0.,0.])
                    t[0]+=1
                    t[1]+=float(margin>0)+.5*float(margin==0)
                    t[2]+=margin
    return {k:{"n":n,"accuracy":a/n,"margin":m/n} for k,(n,a,m) in totals.items()}


def _anchor_probe(template,weights,anchor):
    # Same actually observed first input and measured initial ATP, no
    # held-out or alternate learning. Replay only on a fresh native clone.
    mesh=deepcopy(template)
    mesh.zone_connection_weights.copy_(weights)
    body=OrganismPhysiology(2)
    body.zone_atp.copy_(torch.tensor(anchor.initial_atp,dtype=torch.float64))
    body.s.lactate=float(body.zone_atp.mean())
    spikes=torch.zeros(2,1,18)
    spikes[anchor.zone,0,anchor.source]=anchor.amplitude
    frame,_=_tick(mesh,body,spikes)
    return tuple(frame.activity[0,:2].tolist())


def _alignment(activity,label):
    return (activity[label]-activity[1-label])/max(sum(activity),1e-12)


class _MetaStudy:
    def __init__(self,mode,weights):
        self.mode=mode
        self.selector=Selector() if mode.startswith("adaptive") else None
        self.consensus=Consensus(weights) if mode!="adaptive_no_protection" else None
        self.remap=RemapBook() if mode in ("history_remap","adaptive_full") else None
        self.retention_loss=0.
        self.anchors=OrderedDict()
        self.probe_calls=0
        self.probe_ns=0
        self.strength_sum=0.
        self.remap_events=Counter()

    def choose(self,context):
        choice=self.selector.choose(**context) if self.selector else None
        return choice, choice.arm if choice else "history"

    def protect(self,anchor,teacher,trace,mesh,credit):
        strength=.8 if self.mode=="history_protected" else .2
        if self.mode=="adaptive_full":
            strength=.2+.6*self.retention_loss
        if self.consensus is None:
            return trace,0.,"unprotected"
        state="fixed"
        if self.remap:
            strength,state=self.remap.strength(anchor.key if anchor else None,teacher,strength)
        self.remap_events[state]+=1
        self.strength_sum+=strength
        return self.consensus.protect(trace,mesh.zone_targets,credit,strength),strength,state

    def complete(self,choice,template,before,after,anchor,teacher):
        if self.consensus is not None:
            self.consensus.observe_actual(before,after)
        utility=None; gain=None; old_gain=None; calls=0
        started=perf_counter_ns()
        if choice is not None and choice.probe:
            if anchor is None:
                raise AssertionError("bounded probe without first active input")
            post=_anchor_probe(template,after,anchor)
            calls+=1
            gain=_alignment(post,teacher)-_alignment(anchor.first_activity,teacher)
            prior=next((x for k,x in self.anchors.items() if k!=anchor.key),None)
            if prior is not None:
                old_anchor,old_teacher=prior
                old_before=_anchor_probe(template,before,old_anchor)
                old_after=_anchor_probe(template,after,old_anchor)
                calls+=2
                old_gain=_alignment(old_after,old_teacher)-_alignment(old_before,old_teacher)
            utility=gain-.5*max(0.,-(old_gain or 0.))
            if self.mode=="adaptive_full" and old_gain is not None:
                share=max(0.,-old_gain)/max(abs(gain)+abs(old_gain),1e-12)
                self.retention_loss=.7*self.retention_loss+.3*share
            self.probe_calls+=calls
            self.probe_ns+=perf_counter_ns()-started
        if self.selector is not None:
            self.selector.complete(choice,utility)
            if anchor is not None:
                self.anchors.pop(anchor.key,None)
                self.anchors[anchor.key]=(anchor,teacher)
                if len(self.anchors)>16:
                    self.anchors.popitem(last=False)
        return {"probe_calls":calls,"utility":utility,"current_gain":gain,"old_gain":old_gain}

    def report(self):
        return {"selector":self.selector.report() if self.selector else None,
                "probe_calls":self.probe_calls,"probe_ns":self.probe_ns,
                "retained_anchors":len(self.anchors),"strength_sum":self.strength_sum,
                "confirmed_remaps":self.remap.confirmed if self.remap else 0,
                "remap_events":dict(self.remap_events)}


@torch.no_grad()
def qualify(*,seed=71,regime="reliable",repeats=4,adaptive_panel=False):
    _guard()
    if (type(seed) is not int or not 0<=seed<=2**31-1 or regime not in REGIMES
            or type(repeats) is not int or not 2<=repeats<=8 or type(adaptive_panel) is not bool):
        raise ValueError("bounded experiment")
    start=perf_counter_ns()
    template=_owner(seed)
    template_before=deepcopy(template)
    modes=MODES+META_MODES if adaptive_panel else MODES
    match=MATCH+META_MODES if adaptive_panel else MATCH
    weights={mode:template.zone_connection_weights.clone() for mode in modes}
    controllers={m:_MetaStudy(m,weights[m]) for m in META_MODES} if adaptive_panel else {}
    labels,visits=_schedule(seed,regime,repeats)
    cases=_eval_cases(seed,labels)
    initial=_evaluation(template,weights["native_budget"],labels,cases)
    all_receipts=[]
    snapshots={}
    for index,v in enumerate(visits):
        prepared={}
        for mode in modes:
            arm_started=perf_counter_ns()
            mesh,body,sample,traces,forecast,observed,context,anchor=_observe(template,weights[mode],v,cut=mode=="cue_cut")
            choice=None
            if mode in controllers:
                choice,selected=controllers[mode].choose(context)
            else:
                selected=mode if mode in traces else "history"
            teacher=(1-v.teaching if mode=="reverse" else v.random_teaching if mode=="random_teacher"
                     else None if mode=="zero" else v.teaching)
            # Teacher is introduced only after actual physical observations.
            credit=_credit(teacher)
            trace=traces[selected]
            strength=0.; remap_state=None
            if mode in controllers:
                trace,strength,remap_state=controllers[mode].protect(anchor,teacher,trace,mesh,credit)
            report,projected=_trial(mesh,sample,credit,trace,.035)
            caps,signs,raw_caps,limits=_capacity(mesh.zone_connection_weights,projected,body,forecast)
            prepared[mode]=(mesh,body,caps,signs,limits,report,context,observed,raw_caps,choice,selected,anchor,teacher,strength,remap_state,perf_counter_ns()-arm_started)
        target=min(int(_f(L1_CAP)*GRID/2),*(sum(prepared[m][2]) for m in match))
        receipts={}
        for mode,(mesh,body,caps,signs,limits,report,context,observed,raw_caps,choice,selected,anchor,teacher,strength,remap_state,prepare_ns) in prepared.items():
            settle_started=perf_counter_ns()
            desired=target if mode in match else 0
            if mode not in match:
                assert sum(caps)==0 and report["native_actual_l1"]==0.
            previous=weights[mode]
            weights[mode], paid=_settle(mesh,body,caps,signs,limits,desired)
            meta=None
            if mode in controllers:
                meta=controllers[mode].complete(choice,template,previous,weights[mode],anchor,teacher)
                meta.update(selected=selected,strength=strength,remap_state=remap_state)
            receipts[mode]={"native":report,"paid":paid,"native_grid_capacity":sum(raw_caps),
                            "payable_grid_capacity":sum(caps),"context":context,
                            "zonal_observed_residual":observed[0],"recurrent_observed_residual":observed[1],"meta":meta,
                            "train_ns":prepare_ns+perf_counter_ns()-settle_started}
        costs=[receipts[m]["paid"]["cost"] for m in match]
        assert all(c==costs[0] for c in costs)
        debits=[receipts[m]["paid"]["disposable_atp_debit"] for m in match]
        assert max(debits)-min(debits)<=4e-16
        all_receipts.append({"index":index,"visit":vars(v),"matched_quanta":target,
                             "arms":receipts})
        if index+1 in (len(visits)//2,len(visits)):
            snapshots[str(index+1)]={m:_evaluation(template,w,labels,cases) for m,w in weights.items()}
    assert torch.equal(weights["cue_cut"][:,2:11],template.zone_connection_weights[:,2:11]), "cut cue acquired learning"
    for mode in ("zero","trace_off"):
        assert torch.equal(weights[mode],template.zone_connection_weights)
        assert all(s[mode]==initial for s in snapshots.values())
    from .audit_factorized_settlement import assert_owner
    assert_owner(template,template_before)
    checkpoint_a=snapshots[str(len(visits)//2)]
    checkpoint_b=snapshots[str(len(visits))]
    summary={}
    for m in modes:
        a,b=checkpoint_a[m],checkpoint_b[m]
        summary[m]={"a_acquisition":a["0:0:all"],"b_acquisition":b["1:0:all"],
                    "a_unique_retention":b["0:0:unique"],"a_shared_retention":b["0:0:shared"],
                    "balanced_accuracy":sum(x["accuracy"] for x in
                        (a["0:0:all"],b["1:0:all"],b["0:0:unique"]))/3,
                    "balanced_margin":sum(x["margin"] for x in
                        (a["0:0:all"],b["1:0:all"],b["0:0:unique"]))/3,
                    "cumulative_actual_l1":sum(r["arms"][m]["paid"]["actual_l1"] for r in all_receipts),
                    "cumulative_atp_debit":sum(r["arms"][m]["paid"]["disposable_atp_debit"] for r in all_receipts),
                    "cumulative_train_ns":sum(r["arms"][m]["train_ns"] for r in all_receipts)}
    return {"seed":seed,"regime":regime,"repeats":repeats,"price":PRICE,"grid":GRID,
            "labels":labels,"initial":initial,"snapshots":snapshots,"summary":summary,
            "adaptive_panel":adaptive_panel,"meta":{m:c.report() for m,c in controllers.items()},
            "receipt_count":len(all_receipts),"zero_matched_visits":sum(r["matched_quanta"]==0 for r in all_receipts),
            "receipts":all_receipts,"elapsed_ns":perf_counter_ns()-start,
            "scope":"disposable episodic native Mesh+physiology; exact matched actual stored drift, no live trainer or physical energy claim"}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,action="append")
    parser.add_argument("--regime",choices=REGIMES,action="append")
    parser.add_argument("--repeats",type=int,default=4)
    parser.add_argument("--adaptive-panel",action="store_true")
    args=parser.parse_args()
    print(json.dumps([qualify(seed=s,regime=r,repeats=args.repeats,adaptive_panel=args.adaptive_panel)
                      for s in (args.seed or [71,83,97]) for r in
                      (args.regime or list(REGIMES))],indent=2))
