"""I-18 local net-change receipts, scoped to native FF mutation sites.
Exclusive owner; no dense weight snapshot across an interval. Dense native
learning/decay is unchanged and candidate masks are still scanned. Ordinary
PyTorch version counters detect uninstrumented writes *inside* the interval;
.data, raw storage writes, external ABA and concurrent mutation are unsupported.
Topology changes at instrumented sites invalidate just those addresses; new
contacts at those addresses become eligible in the next learning interval.
"""
import copy
import math
import torch
from ..core.local_credit_hooks import ACTIVE
from .episodic_responsibility import Receipt
from .transactional_credit import TransactionalCredit, _integer, _native_stamp


def _version(s):
    return (id(s.w_fast), s.w_fast._version, id(s.mask), s.mask._version)


class _Observation:
    def __init__(self, synapses, limit):
        self.synapses = synapses
        self.zones = {id(s): z for z,s in enumerate(synapses)}
        self.versions = [_version(s) for s in synapses]
        self.limit = limit
        self.closed = False
        self.initial = {}
        self.replaced = set()
        self.topology_count = [0]*len(synapses)
        self.support_known = [False]*len(synapses)
        self.skipped_decay_scans = 0
        self.error = None
        self.calls = 0
        self.scanned = 0
        self.index_visits = 0
        self.sampled = 0

    def owns(self,s):
        return not self.closed and id(s) in self.zones

    def check(self,s):
        z=self.zones[id(s)]
        if _version(s)!=self.versions[z]:
            self.error='unobserved fast-weight or mask mutation'
        return z

    def sample(self,z,coords):
        if self.error:return
        s=self.synapses[z]
        fresh=[]
        for r,p in coords:
            key=(z,int(r),int(p))
            if key not in self.initial:fresh.append(key)
        if len(self.initial)+len(fresh)>self.limit:
            self.error='local observation capacity exceeded';return
        if fresh:
            r,p=zip(*[(k[1],k[2]) for k in fresh])
            values=s.w_fast[list(r),list(p)].detach().cpu().tolist()
            self.sampled+=len(fresh)
            if not all(math.isfinite(v) for v in values):
                self.error='nonfinite fast weight';return
            self.initial.update(zip(fresh,values))

    @torch.no_grad()
    def before_write(self,s,kind,delta,coords):
        z=self.check(s);self.calls+=1
        if self.error:return
        if kind=='topology':
            if coords.shape[0]>self.limit:
                self.error='topology observation capacity exceeded';return
            rows=coords.detach().cpu().tolist()
            self.topology_count[z]+=len(rows)
            new=self.replaced | {(z,r,p) for r,p in rows}
            if len(new)>self.limit:
                self.error='topology observation capacity exceeded';return
            self.replaced=new
        else:
            # Include nonzero existing weights: clamp/mask can change them even
            # if requested update is zero. Bounds must contain zero.
            lo,hi=s._fast_weight_bounds()
            if not lo<=0<=hi:
                self.error='unsupported fast weight bounds';return
            # First fast-write observes existing support. Later multiplicative
            # decay cannot create a nonzero coordinate, and every new nonzero
            # from native learn must have nonzero requested delta. Topology
            # writes are separately observed. Ordinary version checks prohibit
            # unobserved mutations between these sites.
            if self.support_known[z] and kind=='decay':
                self.skipped_decay_scans+=1;return
            if self.support_known[z]:
                mask=delta.ne(0)
            else:
                mask=s.w_fast.ne(0)
                if kind=='learn':mask.logical_or_(delta.ne(0))
                self.support_known[z]=True
            self.scanned+=mask.numel()
            if int(mask.count_nonzero())>self.limit:
                self.error='local observation capacity exceeded';return
            rows=mask.nonzero().cpu().tolist()
        self.index_visits+=len(rows)
        self.sample(z,rows)

    def after_write(self,s):
        self.versions[self.zones[id(s)]]=_version(s)

    @torch.no_grad()
    def finish(self):
        for s in self.synapses:self.check(s)
        if self.error:raise RuntimeError(self.error)
        out={}
        for z,s in enumerate(self.synapses):
            keys=[k for k in self.initial if k[0]==z]
            if not keys:continue
            r,p=zip(*[(k[1],k[2]) for k in keys]);ix=(list(r),list(p))
            values=s.w_fast[ix].detach().cpu().tolist()
            masks=s.mask[ix].detach().cpu().tolist()
            for k,v,m in zip(keys,values,masks):
                if not math.isfinite(v):raise ValueError('nonfinite final weight')
                out[k]=(float(self.initial[k]),float(v),bool(m))
        return out


def _record(ledger,episode,tick,loss,rows,replaced):
    if not math.isfinite(loss) or loss<0:raise ValueError('invalid loss')
    ledger.advance(tick);ledger.last_episode=episode
    invalidated=0
    for k in list(ledger.claims):
        a,b,m=rows[k]
        if k in replaced or a!=ledger.expected[k] or not m or a*b<=0:
            invalidated+=int(k in replaced);ledger._drop_contact(k);continue
        if abs(b)<abs(a):
            ledger.claims[k]={e:v*abs(b/a) for e,v in ledger.claims[k].items()}
        ledger.expected[k]=b
    candidates=[]
    for k,(a,b,m) in rows.items():
        if not m or k in replaced:continue
        growth=max(0.,abs(b)-abs(a)) if a*b>0 else abs(b)
        if growth:candidates.append((growth,k,math.copysign(growth,b),b))
    candidates.sort(key=lambda c:(-c[0],c[1]))
    chosen=candidates[:min(ledger.per_episode,ledger.max_claims)]
    ledger.receipts[episode]=Receipt(episode,tick,float(loss))
    for _,k,v,b in chosen:
        ledger.claims.setdefault(k,{})[episode]=v;ledger.expected[k]=b
    while len(ledger.receipts)>ledger.capacity or ledger.count>ledger.max_claims:
        ledger._remove_episode(next(iter(ledger.receipts)))
    return dict(observed_growth_l1=math.fsum(c[0] for c in candidates),
                recorded_growth_l1=sum(c[0] for c in chosen),recorded_contacts=len(chosen),
                topology_invalidated_contacts=invalidated)


class LocalCredit(TransactionalCredit):
    """Use begin/commit/abort exclusively; capture/save use I-17 semantics.
    max_observed is an interval scratch limit, not a persisted ledger limit.
    Native topology changes outside a scoped interval still require I-17
    zone notification. No automatic host checkpoint or NREM attachment.
    """
    def __init__(self,synapses,epochs,*,max_observed=16384,**limits):
        super().__init__(synapses,epochs,**limits)
        self.max_observed=_integer(max_observed,1)
        self._scope=None

    def begin(self,episode,tick,epochs):
        self._guard(tick,epochs)
        active = ACTIVE.get()
        if active is not None:
            if not getattr(active, 'closed', False):
                raise RuntimeError('nested local observation')
            # Contexts copied during a completed scope may still retain its
            # value; they must not treat a closed observer as a live owner.
            ACTIVE.set(None)
        if _integer(episode)<=self.last_started:raise ValueError('duplicate or old episode')
        obs=_Observation(self.synapses,self.max_observed)
        # Only tracked values are sampled at the beginning, not full matrices.
        for z in range(len(self.synapses)):
            obs.sample(z,[(r,p) for zz,r,p in self.ledger.claims if zz==z])
        if obs.error:raise RuntimeError(obs.error)
        token=object();self.ledger.advance(tick);self.last_started=episode
        self.pending=(token,episode,tick,obs)
        self._scope=ACTIVE.set(obs)
        return token

    def commit(self,token,tick,loss,epochs):
        self._guard(tick,epochs,idle=False,check_native=False)
        if self.pending is None or token is not self.pending[0]:raise ValueError('wrong transaction token')
        _,episode,start,obs=self.pending
        if ACTIVE.get() is not obs:raise RuntimeError('wrong observation scope')
        if tick<=start:raise ValueError('no elapsed physical tick')
        native=_native_stamp(self.synapses)
        for z,(a,b) in enumerate(zip(self.native_stamp,native)):
            if any(x>y for x,y in zip(a,b)) or sum(b)-sum(a)!=obs.topology_count[z]:
                raise RuntimeError('unobserved topology event')
        rows=obs.finish()
        candidate=copy.deepcopy(self.ledger)
        result=_record(candidate,episode,tick,loss,rows,obs.replaced)
        self._release_scope(obs)
        self.ledger=candidate;self.native_stamp=native;self.pending=None
        return {**result,'mutation_calls':obs.calls,'dense_mask_cells':obs.scanned,
                'index_visits':obs.index_visits,'initial_values_sampled':obs.sampled,
                'skipped_decay_scans':obs.skipped_decay_scans,
                'topology_events':sum(obs.topology_count),'replaced_addresses':len(obs.replaced)}

    def _release_scope(self, obs):
        # A copied Context can see the same ACTIVE value, but it does not own
        # the originating ContextVar token. Reset must succeed before the
        # transaction publishes its ledger or clears the pending ticket.
        if ACTIVE.get() is not obs:
            raise RuntimeError('wrong observation scope')
        try:
            ACTIVE.reset(self._scope)
        except ValueError as exc:
            raise RuntimeError('wrong observation context') from exc
        obs.closed=True
        self._scope=None

    def abort(self,token,tick,epochs):
        candidate=self._aborted_ledger(token,tick,epochs)
        self._release_scope(self.pending[3])
        self.ledger=candidate;self.pending=None;self.aborted+=1
        # All claims are gone; native counter changes still require explicit
        # notify_generations before any further use, as in I-17.
