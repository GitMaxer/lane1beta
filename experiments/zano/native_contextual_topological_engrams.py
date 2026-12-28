"""Wave52 one isolated native owner, frozen common prefix encoder, context-
owned graph images and per-UID causal growth windows. No task labels enter
routing; only the actual silent-boundary recurrent vector. All native credit
is confined to the suffix, with original Wave46 learn/update cap.
"""
from dataclasses import dataclass,field
from time import perf_counter_ns
import numpy as np
import torch

from native_plasticity_credit import NativeCreditSession
from plasticity_credit import CreditPolicy,CreditRouter
from native_contextual_engrams import _flat,_dominant
from native_recurrent_neurogenesis import Episode,input_at,utility,digest
from recurrent_neurogenesis import GrowthPolicy,DemandLedger,GrowthBudget,make_edit,install,assess
from contextual_engrams import FALLBACK
from self_organizing_context import SelfOrganizingContexts,LifePolicy,LifeDecision
from contextual_topological_engrams import (TopologyStore,PrefixCone,DonorRegistry,image_digest,same)


@dataclass(frozen=True)
class Trial:
    prefix: tuple
    suffix: Episode

    def __post_init__(self):
        if not 2<=len(self.prefix)<=16 or self.prefix[-1] or type(self.suffix) is not Episode:
            raise ValueError("silent prefix boundary")


@dataclass(frozen=True)
class BoundarySample:
    episode: Episode
    state: tuple


@dataclass
class BankGrowth:
    ledger: object
    count: int=0
    pending: object=None
    donors: tuple=()
    later: list=field(default_factory=list)


def copy_to(o,image):
    t,w,_,_,_=image;k=o.connections_per_source;z=o.n_zones*o.n_population
    if not t.flags.writeable:t=t.copy()
    if not w.flags.writeable:w=w.copy()
    o.zone_targets.copy_(torch.from_numpy(t[:z].reshape(o.n_zones,o.n_population,k)))
    o.recurrent_targets.copy_(torch.from_numpy(t[z:]))
    o.zone_connection_weights.copy_(torch.from_numpy(w[:z].reshape(o.n_zones,o.n_population,k)))
    o.recurrent_connection_weights.copy_(torch.from_numpy(w[z:]))


def replay_suffix(o,sample):
    """Actual boundary activity, not zero-state replay. Prefix encode is
    common and is not rerun or altered by candidate structural edit.
    """
    e=sample.episode
    o.population_state.copy_(torch.tensor([sample.state],dtype=torch.float32))
    o.eligibility.zero_();o.recurrent_eligibility.zero_()
    for i in range(len(e.pulses)):
        tick=o.last_tick_id+1;x,w,c=input_at(o,e,i,tick)
        f=o.integrate(x,w,c,tick)
    a=f.activity[0].numpy().copy()
    return a,utility(a,e.credit)


class TopologicalSession:
    MODES=("global_growth","context_weights","topology_sparse","topology_dense")
    def __init__(self,owner,mode="topology_sparse",life=LifePolicy(),
                 growth=GrowthPolicy(),block=8):
        if mode not in self.MODES or type(block) is not int or not 4<=block<=16:
            raise ValueError("topology mode")
        self.native=NativeCreditSession(owner,"history_budget",CreditPolicy())
        self.mode,self.life,self.growth,self.block=mode,life,growth,block
        self.generations=np.zeros(tuple(owner.recurrent_targets.shape),np.int64)
        self.store=TopologyStore(self.capture(),owner.n_population,life,dense=mode=="topology_dense")
        self.contexts=SelfOrganizingContexts(owner.n_population,life)
        self.budget=GrowthBudget(growth)
        self.banks={};self.donors=DonorRegistry();self.last_id=-1
        self.probe_ticks=0;self.nominal_ticks=0;self.proofs=0;self.edits=0
        self.proof_audit_ticks=0;self.verified_proofs=0
        self.donor_edits=0;self.probe_ns=0;self.store_ns=0;self.train_ns=0;self.controller_ns=0
        self.births=0;self.replacements=0;self.switches=0;self.last_uid=None
        self.prefix_ticks=0;self.suffix_ticks=0;self.active_uid=None

    @property
    def owner(self):return self.native._owner
    @property
    def logical_steps(self):return self.owner.total_steps
    @property
    def total_updates(self):return self.owner.total_updates

    def capture(self):
        t=_flat(self.native._targets);w=_flat(self.native._weights)
        z=self.owner.n_zones*self.owner.n_population
        g=np.concatenate((np.zeros((z,t.shape[1]),np.int64),self.generations),axis=0)
        s=np.concatenate([a.reshape(-1,t.shape[1]) for a in self.native.router.signed],axis=0)
        i=np.concatenate([a.reshape(-1,t.shape[1]) for a in self.native.router.importance],axis=0)
        return t,w,g,s,i

    def _router(self,image):
        prior=self.native.router
        fresh=CreditRouter(tuple(t.numpy() for t in self.native._targets),
            tuple(w.numpy()>0 for w in self.native._weights),prior.mode,prior.policy)
        fresh.last_tick=prior.last_tick
        for field,rows in (("signed",image[3]),("importance",image[4])):
            a,b=getattr(fresh,field);z=a.size//a.shape[-1]
            a[:]=rows[:z].reshape(a.shape);b[:]=rows[z:]
        self.native.router=fresh

    def _load(self,image):
        self.native._guard()
        if self.native.router.pending:raise ValueError("pending credit")
        z=self.owner.n_zones*self.owner.n_population
        # Boundary switch while preserving physical population state. Both
        # transient native traces and router history are cleared; restore
        # ONLY this UID's settled signed/importance state.
        copy_to(self.owner,image)
        self.generations[:]=image[2][z:]
        self._router(image)
        for e in self.native._traces:e.zero_()
        self.native._guard()
        assert same(self.capture(),image)

    def graph(self):
        return self.owner.recurrent_targets.numpy(),self.owner.recurrent_connection_weights.numpy(),self.generations

    def graph_receipt(self):
        t,w,g=self.graph()
        return dict(targets=t.tolist(),weights=w.tolist(),generations=g.tolist())

    def _select(self,a,learn):
        if self.mode=="global_growth":
            return LifeDecision(FALLBACK,None,"global",float(np.linalg.norm(a)),0.,0.,0,None,False,())
        return self.contexts.recognize(a,learn=learn,safe_pairs=())

    def _transfers(self,d):
        transfers=self.store.transfer(d.events,self.contexts.active)
        for e in transfers:
            if e.kind in ("archive_evict","archive_expire"):
                self.banks.pop(e.uid,None);self.donors.forget(e.uid)
        return transfers

    def _prefix(self,o,trial,live):
        e=trial.suffix
        pre=Episode(e.episode_id,trial.prefix,e.energy,e.ado,e.da,e.nmda,e.credit)
        gains=[]
        for i in range(len(pre.pulses)):
            tick=o.last_tick_id+1;x,w,c=input_at(o,pre,i,tick)
            f=self.native.step(x,w,c) if live else o.integrate(x,w,c,tick)
            gains.append(float(f.local_chemical_gain.mean()))
        return f.activity[0].numpy().copy(),gains

    @torch.no_grad()
    def train(self,trial):
        if type(trial) is not Trial or trial.suffix.episode_id<=self.last_id:
            raise ValueError("trial order")
        e=trial.suffix;start=perf_counter_ns()
        self.native.reset_episode()
        t=perf_counter_ns();self._load(self.store.base);self.store_ns+=perf_counter_ns()-t
        feature,gains=self._prefix(self.owner,trial,True)
        self.prefix_ticks+=len(trial.prefix)
        d=self._select(feature,True);transfers=self._transfers(d)
        uid=self.store.uid(d.bank)
        assert uid==FALLBACK or d.uid==uid
        if self.last_uid is not None and uid!=self.last_uid:self.switches+=1
        self.last_uid=uid;self.active_uid=uid
        t=perf_counter_ns()
        initial=self.store.materialize(uid);before=image_digest(initial)
        self._load(initial);self.store_ns+=perf_counter_ns()-t
        # Frozen prefix leaves a real nonzero state; no hidden label used.
        state=self.owner.population_state[0].numpy().copy()
        assert np.array_equal(feature,state)
        pre=np.zeros(self.owner.n_population,np.float32);cue_key=None
        for i in range(len(e.pulses)):
            tick=self.native.next_tick;x,w,c=input_at(self.owner,e,i,tick)
            if i==0:cue_key=_dominant(x)
            f=self.native.step(x,w,c);a=f.activity[0].numpy().copy()
            if i+1<len(e.pulses):pre=np.maximum(pre,a)
            gains.append(float(f.local_chemical_gain.mean()))
        self.suffix_ticks+=len(e.pulses)
        credit=np.asarray(e.credit,np.float32)
        r=self.native.reward(torch.from_numpy(credit),c.plasticity_at(tick))
        self.train_ns+=perf_counter_ns()-start
        if self.mode!="global_growth":self.contexts.settle(d,cue_key,credit)
        self.last_id=e.episode_id;availability=float(np.mean(gains))
        self.budget.observe(e.episode_id,availability)
        # Only admitted context UIDs grow; global comparator can grow fallback.
        # Ambiguous provisional observations cannot overwrite any active UID.
        struct=None
        if self.mode!="context_weights" and (uid!=FALLBACK or self.mode=="global_growth"):
            struct=self._observe(uid,BoundarySample(e,tuple(map(float,state))),pre,a,credit)
        t=perf_counter_ns();after=self.store.commit(uid,self.capture());self.store_ns+=perf_counter_ns()-t
        # Verify all inactive bank images remain unmodified by current writes
        # via immutable pool ownership; explicit active graph round-trip.
        assert after==image_digest(self.capture())
        return dict(episode_id=e.episode_id,decision=d,transfers=transfers,uid=uid,
            feature=tuple(map(float,feature)),cue_key=cue_key,pre=tuple(map(float,pre)),
            activity=tuple(map(float,a)),availability=availability,utility=utility(a,e.credit),
            native=r,structure=struct,before_sha256=before,after_sha256=after,
            store_sha256=self.store.digest(),tokens=self.budget.tokens,
            retained_bytes=self.store.retained_bytes,numeric_bytes=self.store.numeric_bytes,
            index_bytes=self.store.index_bytes,shared_rows=self.store.shared_rows,
            active=tuple(sorted(self.store.occupants.items())),archived=tuple(self.store.archives))

    def _observe(self,uid,sample,pre,post,credit):
        t=perf_counter_ns()
        b=self.banks.setdefault(uid,BankGrowth(DemandLedger(self.owner.n_population,self.growth)))
        b.count+=1
        if b.count<=self.block:
            b.ledger.observe(sample.episode.episode_id,pre,post,credit)
            if b.count==self.block:
                rank=b.ledger.rank(*self.graph())
                candidates=self.donors.candidates(uid,rank) if uid!=FALLBACK else [(n,()) for n in rank]
                b.pending,b.donors=candidates[0] if candidates else (None,())
                b.ledger.clear()
                self.controller_ns+=perf_counter_ns()-t
                return dict(kind="nominate",uid=uid,ranking=rank,nomination=b.pending,
                            donors=b.donors,graph=self.graph_receipt())
        else:
            b.later.append(sample)
            if b.count==2*self.block:
                self.controller_ns+=perf_counter_ns()-t
                rec=self._validate(uid,b)
                b.count=0;b.pending=None;b.donors=();b.later.clear()
                return rec
        self.controller_ns+=perf_counter_ns()-t
        return None

    @torch.no_grad()
    def _validate(self,uid,b):
        es=tuple(b.later);n=b.pending
        rec=dict(kind="validate",uid=uid,nomination=n,donors=b.donors,ids=tuple(x.episode.episode_id for x in es),
            graph=self.graph_receipt(),edit=None,verdict=None,reason="no_candidate",certificates=(),
            off=(),on=(),nominal_ticks=0,actual_ticks=0,rollback=False)
        if n is None:return rec
        assert all(x.episode.episode_id>n.cutoff for x in es)
        if not self.budget.can_edit():rec["reason"]="energy_or_edit_cap";return rec
        try:edit=make_edit(*self.graph(),n,self.growth)
        except ValueError:rec["reason"]="stale_or_protected";return rec
        rec["edit"]=edit
        cone=PrefixCone(*self.graph(),self.owner.zone_targets.numpy(),self.owner.zone_connection_weights.numpy(),edit)
        cert=tuple(cone.from_state(x.episode.episode_id,x.episode.pulses,x.episode.credit,x.state) for x in es)
        nominal=2*sum(c.ticks for c in cert);actual=2*sum(c.ticks for c in cert if not c.no_credit_influence)
        rec.update(certificates=cert,nominal_ticks=nominal)
        if actual and not self.budget.can_probe(actual):rec["reason"]="probe_budget";return rec
        if actual:self.budget.charge_probe(actual)
        self.nominal_ticks+=nominal;self.proofs+=sum(c.no_credit_influence for c in cert)
        start=perf_counter_ns()
        before=image_digest(self.capture());state=(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        off=self.native.snapshot();on=self.native.snapshot();g=self.generations.copy()
        old=digest(on,g)
        install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit)
        u=[];v=[];delta=[];ticks=0
        for x,c in zip(es,cert):
            if c.no_credit_influence:
                if self.mode=="topology_dense":
                    _,a=replay_suffix(off,x);_,z=replay_suffix(on,x)
                    assert a==z,("invalid zero-effect certificate",c)
                    self.proof_audit_ticks+=2*c.ticks;self.verified_proofs+=1
                u.append(None);v.append(None);delta.append(0.);continue
            _,a=replay_suffix(off,x);_,z=replay_suffix(on,x)
            u.append(a);v.append(z);delta.append(z-a);ticks+=2*c.ticks
        install(on.recurrent_targets.numpy(),on.recurrent_connection_weights.numpy(),g,edit,reverse=True)
        assert digest(on,g)==old and image_digest(self.capture())==before
        assert state==(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        assert ticks==actual
        self.probe_ticks+=ticks;self.probe_ns+=perf_counter_ns()-start
        verdict=assess(n,rec["ids"],(0.,)*len(delta),delta,self.growth)
        rec.update(verdict=verdict,reason=verdict.reason,off=tuple(u),on=tuple(v),
                   actual_ticks=ticks,rollback=True)
        if verdict.accepted:
            # One live structural transaction on current UID, after native
            # reward. All changed-row credit provenance discarded, no other
            # bank state touched.
            self.native._guard();assert self.native._rewarded
            self.budget.charge_edit()
            image=self.capture()
            install(*self.graph(),edit)
            zrows=self.owner.n_zones*self.owner.n_population
            image[3][zrows+n.source]=0;image[4][zrows+n.source]=0
            self._router(image);self.owner.recurrent_eligibility[n.source].zero_()
            self.native._guard()
            if n.kind=="replace":self.donors.entries.pop((n.source,n.predecessor,uid),None)
            self.donors.observe(uid,n)
            self.edits+=1;self.donor_edits+=bool(b.donors)
            self.births+=n.kind=="birth";self.replacements+=n.kind=="replace"
            rec["installed_graph"]=self.graph_receipt()
        self.budget.check()
        return rec

    @torch.no_grad()
    def evaluate(self,trial):
        before=self.store.digest();state=(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        o=self.native.snapshot()
        o.population_state.zero_();o.eligibility.zero_();o.recurrent_eligibility.zero_()
        copy_to(o,self.store.base)
        a,_=self._prefix(o,trial,False);d=self._select(a,False)
        uid=self.store.uid(d.bank);img=self.store.materialize(uid);copy_to(o,img)
        x,u=replay_suffix(o,BoundarySample(trial.suffix,tuple(map(float,a))))
        assert before==self.store.digest() and state==(self.owner.total_steps,self.owner.total_updates,self.owner.last_tick_id)
        return x,u,d,uid
