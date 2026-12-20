"""Bounded, conservative attribution of observed net FF fast-weight changes.
Research sidecar: no claim of causal credit, no automatic host replay hook.
All capture operations must be on an exclusive, quiescent synapse collection.
"""
from collections import OrderedDict
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Receipt:
    episode: int
    tick: int
    loss: float


@torch.no_grad()
def fast_snapshot(synapses):
    """Transient dense measurement only; not retained per episode."""
    return tuple(s.w_fast.detach().cpu().clone() for s in synapses)


class EpisodeLedger:
    def __init__(self, *, capacity=32, max_claims=4096, per_episode=256, ttl=4096):
        for v in (capacity, max_claims, per_episode, ttl):
            if type(v) is not int or v < 1:
                raise ValueError('positive integer limits required')
        self.capacity, self.max_claims, self.per_episode, self.ttl = capacity, max_claims, per_episode, ttl
        self.receipts = OrderedDict()  # episode -> Receipt
        self.claims = {}  # (column,row,pre) -> {episode:signed share}
        self.expected = {}  # last observed actual fast value for tracked contacts
        self.last_episode = -1
        self.tick = -1
        self.dropped = 0
        self.invalidated = 0

    def _drop_contact(self, key):
        self.invalidated += len(self.claims[key])
        del self.claims[key]; del self.expected[key]

    def _remove_episode(self, ep):
        del self.receipts[ep]
        for key in list(self.claims):
            self.claims[key].pop(ep, None)
            if not self.claims[key]:
                del self.claims[key]; del self.expected[key]
        self.dropped += 1

    def advance(self, tick):
        if type(tick) is not int or tick < self.tick:
            raise ValueError('clock must be monotonic integer')
        self.tick = tick
        for ep, r in list(self.receipts.items()):
            if tick - r.tick > self.ttl:
                self._remove_episode(ep)

    @property
    def count(self):
        return sum(map(len, self.claims.values()))

    def mass(self, ep=None):
        return sum(abs(v) for shares in self.claims.values() for k,v in shares.items() if ep is None or k == ep)

    @torch.no_grad()
    def record(self, episode, tick, loss, before, synapses):
        """Assign only same-sign *net growth* or the remainder after a sign flip.
        Opposing net change attenuates existing same-sign claims proportionally.
        Any unexplained change between observed intervals invalidates that contact.
        Untracked/evicted shares are unowned, never assigned to another episode.
        """
        if type(episode) is not int or episode <= self.last_episode or not math.isfinite(loss) or loss < 0:
            raise ValueError('invalid receipt')
        if type(tick) is not int or tick < self.tick or len(before) != len(synapses):
            raise ValueError('invalid clock/collection')
        after = fast_snapshot(synapses)
        masks = tuple(s.mask.detach().cpu() for s in synapses)
        for a,b,m in zip(before,after,masks):
            if a.shape != b.shape or a.dtype != b.dtype or a.ndim != 2 or not torch.isfinite(a).all() or not torch.isfinite(b).all() or m.shape != b.shape:
                raise ValueError('invalid observation')
        # Verify all existing addresses before changing ledger.
        for z,r,p in self.claims:
            if z >= len(after) or r >= after[z].shape[0] or p >= after[z].shape[1]:
                raise ValueError('incompatible synapse collection')
        self.advance(tick)
        self.last_episode = episode
        for key in list(self.claims):
            z,r,p = key; a,b = float(before[z][r,p]),float(after[z][r,p])
            if a != self.expected[key] or not bool(masks[z][r,p]) or a*b <= 0:
                self._drop_contact(key); continue
            if abs(b) < abs(a):
                ratio = abs(b/a)
                self.claims[key] = {e:v*ratio for e,v in self.claims[key].items()}
            self.expected[key] = b
        candidates = []
        observed_l1 = 0.
        for z,(a,b,m) in enumerate(zip(before,after,masks)):
            # float64 differences avoid rounding-created ownership.
            a,b = a.double(),b.double()
            growth = torch.where(a*b > 0, (b.abs()-a.abs()).clamp_min(0), b.abs())*b.sign()
            growth = growth.masked_fill(~m,0)
            observed_l1 += float(growth.abs().sum())
            for r,p in growth.ne(0).nonzero().tolist():
                v = float(growth[r,p]); candidates.append((abs(v),(z,r,p),v,float(b[r,p])))
        candidates.sort(key=lambda c:(-c[0],c[1]))
        chosen = candidates[:min(self.per_episode,self.max_claims)]
        self.receipts[episode] = Receipt(episode,tick,float(loss))
        for _,key,v,b in chosen:
            self.claims.setdefault(key,{})[episode] = v; self.expected[key] = b
        while len(self.receipts)>self.capacity or self.count>self.max_claims:
            self._remove_episode(next(iter(self.receipts)))
        return dict(observed_growth_l1=observed_l1,recorded_growth_l1=sum(x[0] for x in chosen),recorded_contacts=len(chosen))

    @torch.no_grad()
    def capture(self, episode, synapses, cues, factor=.1):
        """Transfer at most a receipt's surviving signed share, not total fast weight.
        Native generic tags are left intact; this does not assert tag ownership.
        Reject incompatible observations; unexplained changes invalidate claims.
        Return actual rounded transfer, and verify fast/slow conservation locally.
        """
        if episode not in self.receipts or not math.isfinite(factor) or not 0<=factor<=1 or len(cues)!=len(synapses):
            raise ValueError('invalid capture request')
        for s,c in zip(synapses,cues):
            if c.ndim!=1 or c.numel()!=s.n_pre or not torch.isfinite(c).all():
                raise ValueError('invalid cue')
        planned=[]; stale=[]
        for key,shares in self.claims.items():
            if episode not in shares: continue
            z,r,p=key
            if z>=len(synapses) or r>=synapses[z].w_fast.shape[0] or p>=synapses[z].w_fast.shape[1]:
                raise ValueError('incompatible synapse collection')
            s=synapses[z]; f=s.w_fast[r,p]; w=s.w_slow[r,p]; v=shares[episode]
            if not math.isfinite(float(f)) or not math.isfinite(float(w)):
                raise ValueError('nonfinite weight')
            if float(f)!=self.expected[key] or not bool(s.mask[r,p]):
                stale.append(key); continue
            if (not bool(getattr(s, 'learning_enabled', True))
                    or not bool(s._mutable_weight_mask()[r,p])):
                # A protected/read-only contact is temporarily ineligible for
                # capture, not stale: retain its episode claim for a later
                # authorized consolidation pass.
                continue
            if not bool(s.tag[r,p]) or not bool(cues[z][p]) or factor==0: continue
            if v*float(f)<=0: continue
            target=(w+v*factor).clamp(*s._slow_weight_bounds()); d=float(target-w)
            # Rounding must not borrow a different episode's share.
            if d*v<=0 or abs(d)>abs(v) or abs(d)>abs(float(f)): continue
            newfast=(f-d).clamp(*s._fast_weight_bounds())
            if float(newfast)*float(f)<0 or abs(float(newfast))>abs(float(f)):continue
            removed=abs(float(f)-float(newfast))
            if removed>abs(v) or removed==0:continue
            err=abs(float(target)+float(newfast)-float(w)-float(f))
            if err>4*torch.finfo(f.dtype).eps*max(1.,abs(float(w)),abs(float(f))): continue
            planned.append((key,target,newfast,d,removed,err))
        for key in stale:self._drop_contact(key)
        for key,w,f,d,removed,err in planned:
            z,r,p=key;s=synapses[z]
            # Recheck authorization at the actual write boundary. A state
            # change between planning and commit must never bypass PNN/read-only.
            if (not bool(getattr(s, 'learning_enabled', True))
                    or not bool(s._mutable_weight_mask()[r,p])):
                continue
            s.w_slow[r,p]=w;s.w_fast[r,p]=f
            v=self.claims[key][episode]; residual=max(0.,abs(v)-removed)
            if residual: self.claims[key][episode]=math.copysign(residual,v)
            else: del self.claims[key][episode]
            if self.claims[key]:self.expected[key]=float(f)
            else:del self.claims[key];del self.expected[key]
        return dict(transfers=len(planned),slow_l1=sum(abs(x[3]) for x in planned),fast_l1=sum(x[4] for x in planned),sum_error_max=max((x[5] for x in planned),default=0.),stale_contacts=len(stale))

    def report(self):
        return dict(receipts=len(self.receipts),claims=self.count,contacts=len(self.claims),mass=self.mass(),evicted_or_expired=self.dropped,invalidated_claims=self.invalidated,tick=self.tick)
