"""Wave50: bounded, causal recurrent contact competition (CPU research).
Only observed recurrent activity, delivered credit and chemical availability
enter nomination. A proposal is not an edit. Later, disjoint recorded
episodes provide paired native intervention evidence. All costs are explicit
work/availability proxies, NOT measured ATP, FLOPs or wall-time savings.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import numpy as np


@dataclass(frozen=True)
class GrowthPolicy:
    entries: int = 256
    source_top: int = 2
    credit_top: int = 8
    support: int = 2
    agreement: float = .55
    score_floor: float = .12
    source_floor: float = .08
    birth_mass: float = .25
    victim_ceiling: float = .40
    min_gain: float = .003
    harm_tolerance: float = .018
    min_positive: int = 2
    credit_per_episode: int = 8
    token_cap: int = 160
    edit_cost: int = 4
    max_edits: int = 8
    max_probe_ticks: int = 1200

    def __post_init__(self):
        ints=(self.entries,self.source_top,self.credit_top,self.support,self.min_positive,
              self.credit_per_episode,self.token_cap,self.edit_cost,self.max_edits,self.max_probe_ticks)
        if any(type(x) is not int or x<1 for x in ints):
            raise ValueError("positive integer policy")
        if not (self.entries<=4096 and self.source_top<=16 and self.credit_top<=32
                and self.support<=32 and self.min_positive<=32 and self.token_cap<=10000
                and self.credit_per_episode<=64 and self.edit_cost<=self.token_cap
                and self.max_edits<=128 and self.max_probe_ticks<=100000):
            raise ValueError("bounded growth policy")
        floats=(self.agreement,self.score_floor,self.source_floor,self.birth_mass,
                self.victim_ceiling,self.min_gain,self.harm_tolerance)
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in floats):
            raise ValueError("finite policy")
        if not (.5<=self.agreement<=1 and 0<self.score_floor<=2 and 0<self.source_floor<=2
                and 0<self.birth_mass<.5 and 0<self.victim_ceiling<1
                and 0<self.min_gain<=1 and 0<=self.harm_tolerance<=1):
            raise ValueError("growth thresholds")


def _vec(x,n,lo,hi):
    if (not isinstance(x,np.ndarray) or x.dtype!=np.float32 or x.shape!=(n,)
            or not np.isfinite(x).all() or np.any(x<lo) or np.any(x>hi)):
        raise ValueError("growth observation domain")
    return x


def _graph(targets,weights,generations):
    if (not isinstance(targets,np.ndarray) or targets.dtype!=np.int64 or targets.ndim!=2
            or min(targets.shape)<1 or targets.size>2_000_000
            or not isinstance(weights,np.ndarray) or weights.dtype!=np.float32
            or weights.shape!=targets.shape or not np.isfinite(weights).all()
            or np.any(weights<0) or np.any(weights>1)
            or np.any(targets<0) or np.any(targets>=len(targets))
            or not isinstance(generations,np.ndarray) or generations.dtype!=np.int64
            or generations.shape!=targets.shape or np.any(generations<0)):
        raise ValueError("growth graph domain")
    sums=weights.astype(np.float64).sum(1)
    if not np.all((sums==0)|(np.abs(sums-1)<=2e-6)):
        raise ValueError("non-normalized graph")


def row_hash(t,w,g):
    h=hashlib.sha256()
    for a in (t,w,g):h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Nomination:
    source: int
    target: int
    slot: int
    predecessor: int
    generation: int
    kind: str
    score: float
    support: int
    agreement: float
    cutoff: int


@dataclass(frozen=True)
class RowEdit:
    nomination: Nomination
    before_targets: tuple
    before_weights: tuple
    before_generations: tuple
    after_targets: tuple
    after_weights: tuple
    after_generations: tuple
    before_sha256: str
    after_sha256: str


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reason: str
    positive: int
    mean_gain: float
    minimum_gain: float
    benefits: tuple


class DemandLedger:
    """Bounded sparse signed evidence over an explicitly opened observation
    window. No all-pairs NxN state. A source may be observed on many unrelated
    episodes; normalization counts *signed* target evidence, not just hits.
    """
    def __init__(self,width,policy=GrowthPolicy()):
        if type(width) is not int or not 1<=width<=1_000_000 or type(policy) is not GrowthPolicy:
            raise ValueError("ledger domain")
        self.width,self.policy=width,policy
        self.entries=OrderedDict()
        self.last_id=-1
        self.evictions=0

    def clear(self):
        self.entries.clear()

    def observe(self,episode_id,pre,post,credit):
        n,p=self.width,self.policy
        if type(episode_id) is not int or episode_id<=self.last_id:
            raise ValueError("nonmonotonic delivered episode")
        pre=_vec(pre,n,0,2);post=_vec(post,n,0,2);credit=_vec(credit,n,-1,1)
        self.last_id=episode_id
        sources=sorted(np.flatnonzero(pre>=p.source_floor).tolist(),key=lambda i:(-float(pre[i]),i))[:p.source_top]
        dests=sorted(np.flatnonzero(credit).tolist(),key=lambda j:(-abs(float(credit[j])),j))[:p.credit_top]
        for s in sources:
            for t in dests:
                if s==t:continue
                # Negative credit is evidence AGAINST the contact. Equal
                # amplitude/credit with alternating signs cannot accumulate.
                c=float(credit[t]);v=float(pre[s])*c
                signed,mass,positive,count=self.entries.get((s,t),(0.,0.,0,0))
                self.entries[s,t]=(signed+v,mass+abs(v),positive+int(v>0),count+1)
                self.entries.move_to_end((s,t))
                if len(self.entries)>p.entries:
                    self.entries.popitem(last=False);self.evictions+=1

    def rank(self,targets,weights,generations):
        _graph(targets,weights,generations)
        if len(targets)!=self.width:raise ValueError("width")
        p=self.policy;out=[]
        for (s,t),(signed,mass,support,count) in self.entries.items():
            agreement=signed/mass if mass else 0.
            score=signed/count
            if (support<p.support or agreement<p.agreement or score<p.score_floor
                    or np.any((targets[s]==t)&(weights[s]>0))):
                continue
            free=np.flatnonzero(weights[s]==0)
            if len(free):
                k=int(free[0]);kind="birth"
            else:
                # Weak, poorly supported existing contacts compete. Protect
                # concentrated rows; never delete the last live contact.
                if np.count_nonzero(weights[s])<=1:continue
                def victim(k):
                    old=int(targets[s,k])
                    e=self.entries.get((s,old),(0.,0.,0,0))
                    old_score=e[0]/max(1,e[3])
                    return (old_score+float(weights[s,k]),float(weights[s,k]),k)
                candidates=[int(k) for k in np.flatnonzero((weights[s]>0)&(weights[s]<=p.victim_ceiling))]
                if not candidates:continue
                k=min(candidates,key=victim);kind="replace"
            out.append(Nomination(s,t,k,int(targets[s,k]),int(generations[s,k]),kind,
                                  score,support,agreement,self.last_id))
        return sorted(out,key=lambda a:(-a.score,-a.support,a.source,a.target,a.slot))


def make_edit(targets,weights,generations,nomination,policy=GrowthPolicy()):
    """Construct exact immutable before/after row snapshots at the settled
    boundary. A nomination's generation/old target are compare-and-swap IDs;
    weights may have learned since nomination, hence the later before-image.
    """
    _graph(targets,weights,generations)
    p=policy;n=nomination
    if type(n) is not Nomination or not (0<=n.source<len(targets)
            and 0<=n.target<len(targets) and n.source!=n.target
            and 0<=n.slot<targets.shape[1]):
        raise ValueError("nomination")
    s,k=n.source,n.slot
    t,w,g=targets[s].copy(),weights[s].copy(),generations[s].copy()
    if (int(t[k])!=n.predecessor or int(g[k])!=n.generation
            or np.any((t==n.target)&(w>0)) or g[k]>=np.iinfo(np.int64).max-1):
        raise ValueError("stale or duplicate contact")
    at,aw,ag=t.copy(),w.copy(),g.copy()
    if n.kind=="birth":
        if w[k]!=0:raise ValueError("not a vacant slot")
        if float(w.sum())>0:
            aw*=np.float32(1-p.birth_mass);aw[k]=np.float32(p.birth_mass)
        else:aw[k]=1.
    elif n.kind=="replace":
        if not (0<w[k]<=p.victim_ceiling and np.count_nonzero(w)>1):
            raise ValueError("protected or vacant victim")
        # No mass creation: replacement inherits allocation of displaced
        # contact, not its eligibility or identity.
    else:raise ValueError("edit kind")
    at[k]=n.target;ag[k]+=1
    if abs(float(aw.astype(np.float64).sum())-1)>2e-6:
        raise AssertionError("normalized edit")
    return RowEdit(n,tuple(map(int,t)),tuple(map(float,w)),tuple(map(int,g)),
                   tuple(map(int,at)),tuple(map(float,aw)),tuple(map(int,ag)),
                   row_hash(t,w,g),row_hash(at,aw,ag))


def install(targets,weights,generations,edit,*,reverse=False):
    """Atomic-at-caller-boundary compare-and-swap. Exact bitwise rollback only
    while the row still equals its after-image; learned/stale rollback refused.
    """
    _graph(targets,weights,generations)
    if type(edit) is not RowEdit or type(reverse) is not bool:raise ValueError("edit")
    s=edit.nomination.source
    if type(s) is not int or not 0<=s<len(targets):raise ValueError("edit source")
    before=edit.after_sha256 if reverse else edit.before_sha256
    after=edit.before_sha256 if reverse else edit.after_sha256
    if row_hash(targets[s],weights[s],generations[s])!=before:
        raise ValueError("stale row image")
    ts,ws,gs=(edit.before_targets,edit.before_weights,edit.before_generations) if reverse else (
        edit.after_targets,edit.after_weights,edit.after_generations)
    t,w,g=np.array(ts,np.int64),np.array(ws,np.float32),np.array(gs,np.int64)
    if (row_hash(t,w,g)!=after or t.shape!=targets[s].shape
            or w.shape!=t.shape or g.shape!=t.shape or not np.isfinite(w).all()
            or np.any(w<0) or np.any(w>1) or np.any(t<0) or np.any(t>=len(targets))
            or np.any(g<0) or not (float(w.sum())==0 or abs(float(w.sum())-1)<=2e-6)):
        raise ValueError("corrupt row image")
    targets[s]=t;weights[s]=w;generations[s]=g


class GrowthBudget:
    """Token bucket. Availability comes from the actual mesh release gate.
    Each replay tick of EACH arm is charged, accepted edits cost extra.
    No charge is refunded for failed evaluation (work actually performed).
    """
    def __init__(self,policy=GrowthPolicy()):
        self.policy=policy;self.tokens=0;self.earned=0;self.clipped=0
        self.probe_ticks=0;self.edits=0;self.last_id=-1

    def observe(self,episode_id,availability):
        if (type(episode_id) is not int or episode_id<=self.last_id
                or type(availability) not in (float,int) or not math.isfinite(availability)
                or not 0<=availability<=1):raise ValueError("energy order/domain")
        self.last_id=episode_id
        k=int(self.policy.credit_per_episode*availability);self.earned+=k
        self.clipped+=max(0,self.tokens+k-self.policy.token_cap)
        self.tokens=min(self.policy.token_cap,self.tokens+k)

    def can_probe(self,ticks):
        return (type(ticks) is int and ticks>0 and self.edits<self.policy.max_edits
                and self.tokens>=ticks+self.policy.edit_cost
                and self.probe_ticks+ticks<=self.policy.max_probe_ticks)

    def charge_probe(self,ticks):
        if not self.can_probe(ticks):raise ValueError("probe budget")
        self.tokens-=ticks;self.probe_ticks+=ticks

    def can_edit(self):
        return self.edits<self.policy.max_edits and self.tokens>=self.policy.edit_cost

    def charge_edit(self):
        if not self.can_edit():raise ValueError("edit budget")
        self.tokens-=self.policy.edit_cost;self.edits+=1

    def check(self):
        assert self.earned==self.tokens+self.clipped+self.probe_ticks+self.edits*self.policy.edit_cost


def assess(nomination,episode_ids,off,on,policy=GrowthPolicy()):
    """Only post-nomination outcomes may qualify. Same IDs in both matched
    arms supplied by adapter; no evaluation label used in the controller.
    Average signed-credit benefit, worst-episode veto and repeat evidence.
    """
    ids=tuple(episode_ids)
    if (type(nomination) is not Nomination or len(ids)<policy.min_positive
            or any(type(i) is not int or i<=nomination.cutoff for i in ids)
            or tuple(sorted(set(ids)))!=ids or len(off)!=len(ids) or len(on)!=len(ids)
            or any(not math.isfinite(float(x)) for x in (*off,*on))):
        raise ValueError("causal validation domain/order")
    d=tuple(float(b)-float(a) for a,b in zip(off,on))
    mean=math.fsum(d)/len(d);lo=min(d);positive=sum(v>policy.min_gain for v in d)
    if lo < -policy.harm_tolerance:reason="harm_veto"
    elif positive<policy.min_positive:reason="insufficient_repeated_gain"
    elif mean<policy.min_gain:reason="mean_gain_veto"
    else:reason="accepted"
    return Verdict(reason=="accepted",reason,positive,mean,lo,d)
