"""Wave50: actual private native recurrent graph installation and paired
native replay. Not a production owner, not a checkpoint migration. Only
settled episode boundaries may change the recurrent contact identity.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from time import perf_counter_ns
import numpy as np
import torch

from ziwago.cortex.moe_cortex import MeshChemicalSnapshot
from native_plasticity_credit import NativeCreditSession
from plasticity_credit import CreditPolicy,CreditRouter
from recurrent_neurogenesis import (GrowthPolicy,DemandLedger,GrowthBudget,
    make_edit,install,assess)


@dataclass(frozen=True)
class Episode:
    episode_id: int
    # actual delivered input/chemistry replay, not an observer's task label
    pulses: tuple # ticks of (zone, source, amplitude) tuples
    energy: float
    ado: float
    da: float
    nmda: float
    credit: tuple

    def __post_init__(self):
        if (type(self.episode_id) is not int or self.episode_id<0 or not 2<=len(self.pulses)<=16
                or not all(np.isfinite(v) for v in (self.energy,self.ado,self.da,self.nmda))
                or not 0<=self.energy<=1 or not 0<=self.ado<=2
                or not 0<=self.da<=1 or not .1<=self.nmda<=2
                or len(self.credit)<2 or any(not np.isfinite(v) or abs(v)>1 for v in self.credit)):
            raise ValueError("recorded episode domain")
        for tick in self.pulses:
            for z,s,a in tick:
                if type(z) is not int or type(s) is not int or z<0 or s<0 or not np.isfinite(a) or not 0<=a<=2:
                    raise ValueError("pulse domain")


def input_at(o,e,index,tick):
    x=torch.zeros(o.n_zones,1,o.n_population)
    for z,s,a in e.pulses[index]:
        if z>=o.n_zones or s>=o.n_population or x[z,0,s]!=0:raise ValueError("pulse geometry")
        x[z,0,s]=a
    w=torch.ones(o.n_zones)
    c=MeshChemicalSnapshot(tick,"awake",{"ach":.6,"p_release":1.,
        "da_phasic":e.da,"nmda_gain":e.nmda},
        torch.tensor([[e.energy,e.ado,.1]]*o.n_zones,dtype=torch.float32))
    return x,w,c


def digest(o,g):
    h=hashlib.sha256()
    for a in (o.zone_targets,o.zone_connection_weights,o.recurrent_targets,
              o.recurrent_connection_weights):
        h.update(a.numpy().tobytes())
    h.update(g.tobytes())
    return h.hexdigest()


def utility(activity,credit):
    # Signed, delivered native credit is the ONLY validation objective.
    return float(np.dot(activity.astype(np.float64),np.asarray(credit,np.float64)))


@torch.no_grad()
def replay(o,e):
    if len(e.credit)!=o.n_population:raise ValueError("credit width")
    o.population_state.zero_();o.eligibility.zero_();o.recurrent_eligibility.zero_()
    for i in range(len(e.pulses)):
        tick=o.last_tick_id+1
        x,w,c=input_at(o,e,i,tick)
        f=o.integrate(x,w,c,tick)
    a=f.activity[0].numpy().copy()
    return a,utility(a,e.credit)


class GrowthSession:
    """Native Wave46 credit budget on a private native mesh. At accepted
    structural boundaries the router mask/target view is rebuilt; unchanged
    contact history is retained exactly. The edited row's credit traces and
    consolidation statistics are reset to prevent generation leakage.
    """
    MODES=("fixed","random_gated","demand_only","causal")
    def __init__(self,owner,mode="causal",policy=GrowthPolicy(),seed=0):
        if mode not in self.MODES:raise ValueError("growth mode")
        self.native=NativeCreditSession(owner,"history_budget",CreditPolicy())
        self.mode,self.policy=mode,policy
        self.ledger=DemandLedger(owner.n_population,policy)
        self.budget=GrowthBudget(policy)
        self.generations=np.zeros(tuple(owner.recurrent_targets.shape),np.int64)
        self.rng=np.random.default_rng(seed)
        self.last_id=-1;self.pending=None;self.events=[]
        self.train_ns=0;self.probe_ns=0;self.controller_ns=0
        self._delivered={}

    @property
    def owner(self):return self.native._owner

    def graph(self):
        return self.owner.recurrent_targets.numpy(),self.owner.recurrent_connection_weights.numpy(),self.generations

    @torch.no_grad()
    def train(self,e,*,nomination_window):
        if (type(e) is not Episode or e.episode_id<=self.last_id or len(e.credit)!=self.owner.n_population
                or type(nomination_window) is not bool):raise ValueError("episode order")
        if nomination_window and self.pending is not None:raise ValueError("pending nomination")
        start=perf_counter_ns();self.native.reset_episode()
        pre=np.zeros(self.owner.n_population,np.float32)
        gains=[]
        for i in range(len(e.pulses)):
            tick=self.native.next_tick;x,w,c=input_at(self.owner,e,i,tick)
            f=self.native.step(x,w,c)
            a=f.activity[0].numpy().copy()
            if i+1<len(e.pulses):pre=np.maximum(pre,a)
            gains.append(float(f.local_chemical_gain.mean()))
        credit=np.asarray(e.credit,np.float32)
        r=self.native.reward(torch.from_numpy(credit),c.plasticity_at(tick))
        self.train_ns+=perf_counter_ns()-start
        start=perf_counter_ns()
        self.last_id=e.episode_id
        # Both controller evidence and token accrual happen AFTER delivered
        # native learning. A zero proposal remains an observed credit.
        availability=float(np.mean(gains))
        self.budget.observe(e.episode_id,availability)
        if nomination_window and self.mode!="fixed":
            self.ledger.observe(e.episode_id,pre,a,credit)
        # Bounded exact tape for the immediately following validation window.
        if not nomination_window:
            if len(self._delivered)>=32:raise ValueError("validation tape bound")
            self._delivered[e.episode_id]=e
        self.controller_ns+=perf_counter_ns()-start
        return dict(episode_id=e.episode_id,pre=tuple(map(float,pre)),
            activity=tuple(map(float,a)),availability=availability,utility=utility(a,e.credit),
            native=r,graph_sha256=digest(self.owner,self.generations),tokens=self.budget.tokens)

    def nominate(self):
        if self.pending is not None or not self.native._rewarded:raise ValueError("nomination boundary")
        start=perf_counter_ns()
        ranking=self.ledger.rank(*self.graph()) if self.mode!="fixed" else []
        self.pending=(ranking[int(self.rng.integers(len(ranking)))] if self.mode=="random_gated" and ranking
                      else ranking[0] if ranking else None)
        self.ledger.clear();self._delivered.clear()
        self.controller_ns+=perf_counter_ns()-start
        return self.pending,tuple(ranking)

    def _install(self,edit):
        self.native._guard()
        if not self.native._rewarded or self.native.router.pending:raise ValueError("unsettled contact edit")
        prior=self.native.router
        s=edit.nomination.source
        # Pure compare-and-swap first; native tensors are private owned CPU
        # storage, no shared owner. Scratch controller can be discarded on an
        # exception; never retry a partial structural transaction.
        install(*self.graph(),edit)
        fresh=CreditRouter(tuple(t.numpy() for t in self.native._targets),
            tuple(w.numpy()>0 for w in self.native._weights),prior.mode,prior.policy)
        fresh.last_tick=prior.last_tick
        for field in ("signed","importance"):
            a,b=getattr(fresh,field),getattr(prior,field)
            a[0][:]=b[0];a[1][:]=b[1];a[1][s]=0
        self.owner.recurrent_eligibility[s].zero_()
        self.native.router=fresh
        self.native._guard()

    @torch.no_grad()
    def validate(self):
        if not self.native._rewarded:raise ValueError("validation boundary")
        n=self.pending;self.pending=None
        es=tuple(self._delivered.values());self._delivered.clear()
        base=digest(self.owner,self.generations)
        rec=dict(nomination=n,before_sha256=base,after_sha256=base,
            edit=None,verdict=None,reason="no_candidate",probe_ticks=0,
            ids=tuple(e.episode_id for e in es),off=(),on=(),rollback_exact=None,
            tokens_before=self.budget.tokens,tokens_after=self.budget.tokens)
        if n is None:return rec
        if not es or any(e.episode_id<=n.cutoff for e in es):raise ValueError("not later credit")
        if not self.budget.can_edit():
            rec["reason"]="energy_or_edit_cap";return rec
        try:edit=make_edit(*self.graph(),n,self.policy)
        except ValueError:
            rec["reason"]="stale_or_protected";return rec
        rec["edit"]=edit
        if self.mode=="demand_only":
            rec["reason"]="ungated_install"
        else:
            ticks=2*sum(len(e.pulses) for e in es)
            if not self.budget.can_probe(ticks):
                rec["reason"]="probe_budget";return rec
            self.budget.charge_probe(ticks)
            start=perf_counter_ns()
            off=self.native.snapshot();on=self.native.snapshot();g=self.generations.copy()
            state=(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
            before=digest(on,g)
            install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit)
            installed=digest(on,g)
            assert installed!=before
            y0=[];y1=[]
            for e in es:
                a,u=replay(off,e);b,v=replay(on,e);y0.append(u);y1.append(v)
            # Exact reversible structural intervention, on detached twin
            # only. A committed contact's generation never decrements.
            install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit,reverse=True)
            rec["rollback_exact"]=digest(on,g)==before
            assert rec["rollback_exact"]
            assert state==(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
            assert digest(self.owner,self.generations)==base
            verdict=assess(n,rec["ids"],y0,y1,self.policy)
            rec.update(verdict=verdict,reason=verdict.reason,off=tuple(y0),on=tuple(y1),probe_ticks=ticks)
            self.probe_ns+=perf_counter_ns()-start
            if not verdict.accepted:
                rec["tokens_after"]=self.budget.tokens;self.budget.check();return rec
        start=perf_counter_ns()
        self.budget.charge_edit()
        self._install(edit)
        rec["after_sha256"]=digest(self.owner,self.generations)
        assert rec["after_sha256"]!=base
        self.events.append(edit)
        rec["tokens_after"]=self.budget.tokens;self.budget.check()
        self.controller_ns+=perf_counter_ns()-start
        return rec

    def eval(self,episodes):
        before=digest(self.owner,self.generations)
        state=(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        twin=self.native.snapshot();out=[]
        for e in episodes:out.append(replay(twin,e))
        assert before==digest(self.owner,self.generations)
        assert state==(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        return out
