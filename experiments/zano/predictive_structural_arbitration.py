"""Wave55 bounded predictive self-state model. No future observations,
counterfactual outcomes, task labels, or synthetic credit enter the predictor.
Forecasts reorder checks; actual Wave54 coverage and native acceptance remain
necessary. Beta-binomial exchangeability is a heuristic, not a causal model.
"""
from collections import deque,OrderedDict
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ArbitrationPolicy:
    history:int=24
    early_probability:float=.75
    early_history:int=4
    wait_limit:int=2
    waiting_pairs:int=128

    def __post_init__(self):
        if (type(self.history) is not int or not 8<=self.history<=64
                or type(self.early_history) is not int or not 4<=self.early_history<=self.history
                or not math.isfinite(self.early_probability) or not .5<=self.early_probability<=1
                or type(self.wait_limit) is not int or not 1<=self.wait_limit<=8
                or type(self.waiting_pairs) is not int or not 8<=self.waiting_pairs<=1024):
            raise ValueError("arbitration bounds")


def tail_probability(a,b,n,required):
    """P(K >= required) for n future Bernoulli draws with Beta(a,b) posterior.
    Rising-factorial recurrence, bounded horizon, no scipy or factorials.
    a,b are integer pseudo-counts; totals and horizon are small by design."""
    if (any(type(x) is not int for x in (a,b,n,required))
            or min(a,b)<1 or a+b>68 or not 0<=n<=32 or required<0):
        raise ValueError("predictive domain")
    if required==0:return 1.
    if required>n:return 0.
    p=math.prod((b+i)/(a+b+i) for i in range(n));terms=[]
    for k in range(n+1):
        if k>=required:terms.append(p)
        if k<n:p*=((n-k)/(k+1))*((a+k)/(b+n-k-1))
    return min(1.,max(0.,math.fsum(terms)))


def _mean(values,default):
    return math.fsum(values)/len(values) if values else float(default)


@dataclass(frozen=True)
class StateObservation:
    episode_id:int
    sources:bytes
    targets:bytes
    minted:int
    suffix_ticks:int


@dataclass(frozen=True)
class StatePrediction:
    history:int
    cutoff:int
    minted:float
    suffix_ticks:float


@dataclass(frozen=True)
class ContactPrediction:
    cutoff:int
    history:int
    hits:int
    p_next:float
    p_minimum:float
    p8:float
    p_maximum:float
    expected_span:float
    minted_per_episode:float
    paired_ticks_per_episode:float
    nominal_ticks:float
    expected_tokens:float
    headroom:float
    remaining_probe_ticks:int
    affordable:bool


class SelfStateHistory:
    """Exact joint exposure via two bitsets per observed episode. O(W*n/8)
    bytes instead of dense source-by-target matrix; O(W) query per candidate.
    No sample before admission, per UID isolation, zero cross-UID credit.
    """
    def __init__(self,width,policy=ArbitrationPolicy()):
        if type(width) is not int or not 2<=width<=1_000_000:raise ValueError("history width")
        self.width=width;self.policy=policy;self.rows=deque(maxlen=policy.history);self.last_id=-1

    def observe(self,episode_id,pre,credit,source_floor,minted,suffix_ticks):
        if (type(episode_id) is not int or episode_id<=self.last_id
                or type(minted) is not int or not 0<=minted<=64
                or type(suffix_ticks) is not int or not 2<=suffix_ticks<=16
                or not math.isfinite(source_floor) or not 0<source_floor<=2):
            raise ValueError("state order/domain")
        for a,lo,hi in ((pre,0,2),(credit,-1,1)):
            if (not isinstance(a,np.ndarray) or a.dtype!=np.float32 or a.shape!=(self.width,)
                    or not np.isfinite(a).all() or np.any(a<lo) or np.any(a>hi)):
                raise ValueError("state signal domain")
        self.rows.append(StateObservation(episode_id,np.packbits(pre.astype(np.float64)>=source_floor,bitorder="little").tobytes(),
                         np.packbits(credit>0,bitorder="little").tobytes(),minted,suffix_ticks))
        self.last_id=episode_id

    def state(self):
        return StatePrediction(len(self.rows),self.last_id,
            _mean([r.minted for r in self.rows],4),_mean([r.suffix_ticks for r in self.rows],4))

    def contact(self,source,target,minimum,maximum,required,tokens,token_cap,edit_cost,remaining_probe_ticks):
        if (type(source) is not int or type(target) is not int or not 0<=source<self.width
                or not 0<=target<self.width or source==target or not 4<=minimum<=maximum<=32
                or not 2<=required<=maximum or not 0<=tokens<=token_cap or edit_cost<1 or remaining_probe_ticks<0):
            raise ValueError("contact forecast domain")
        h=sum(bool(r.sources[source//8]&(1<<(source%8))) and
              bool(r.targets[target//8]&(1<<(target%8))) for r in self.rows)
        # Beta(1,3): cold-start opportunity rate 1/4; fixed before fresh-seed audit.
        n=len(self.rows);a=1+h;b=3+n-h
        p=lambda k:tail_probability(a,b,k,required)
        span=minimum+math.fsum(1-p(k) for k in range(minimum,maximum))
        state=self.state();nominal=2*state.suffix_ticks*span
        expected=min(float(token_cap),tokens+state.minted*span)
        return ContactPrediction(self.last_id,n,h,a/(a+b),p(minimum),p(min(8,maximum)),p(maximum),
                                 span,state.minted,2*state.suffix_ticks,nominal,expected,
                                 expected-nominal-edit_cost,remaining_probe_ticks,
                                 expected>=nominal+edit_cost and nominal<=remaining_probe_ticks)

    @property
    def payload_bytes(self):
        # two bitmaps + uint64 ID + uint8 minted + uint8 length, no Python overhead.
        return len(self.rows)*(2*((self.width+7)//8)+10)


class WaitingPairs:
    """Reserve a turn for repeatedly bypassed *still locally eligible* pairs.
    No stale proposal kept; no guarantee for vanished or invalid nominees.
    """
    def __init__(self,policy=ArbitrationPolicy()):
        self.policy=policy;self.waits=OrderedDict()

    def age(self,n):return self.waits.get((n.source,n.target),0)

    def settle(self,ranking,selected):
        keys={(n.source,n.target) for n in ranking}
        for k in list(self.waits):
            if k not in keys:del self.waits[k]
        chosen=(selected.source,selected.target) if selected else None
        for n in ranking:
            k=(n.source,n.target)
            if k==chosen:self.waits.pop(k,None);continue
            self.waits[k]=min(self.policy.wait_limit,self.waits.get(k,0)+1);self.waits.move_to_end(k)
            while len(self.waits)>self.policy.waiting_pairs:self.waits.popitem(last=False)

    @property
    def payload_bytes(self):return 9*len(self.waits)


def priority(n,pred,donors,age,policy=ArbitrationPolicy()):
    """Bounded throughput heuristic, never an install decision. For normal
    nominations affordability is a soft preference; aged candidates get a
    turn even when forecasts are adverse. Exactly one winner per UID/window."""
    merit=n.score*(1+.10*bool(donors))*pred.p_maximum/max(1.,pred.nominal_ticks)
    return (age>=policy.wait_limit, bool(pred.affordable), merit)
