"""R06: source-current conditional-cost ordering of exhaustive role clauses.

This is evaluation order of an already specified geometric AND, not HKB graph
search or new facts. Exact CAL source masks predict role-block traffic without
re-running HKB for each permutation. Group-balanced CAL only; HELD never fits.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from itertools import permutations
import math,time,weakref
from .conjunction import ConjunctiveSession,ReadClause,ClauseStamp


@dataclass(frozen=True)
class _CaseProfile:
    hit_masks: tuple[int,...]
    eligible_masks: tuple[int,...]
    role_bytes: tuple[int,...]
    first_payload: tuple[int,...]
    first_digest: tuple[int,...]
    all_mask: int
    page_bytes: int
    group: object


@dataclass(frozen=True)
class CostEstimate:
    score_bytes: float
    source_digest_bytes: float
    qualification_hash_bytes: float
    metadata_pages: float

    @property
    def total_bytes(self):return self.score_bytes+self.source_digest_bytes+self.qualification_hash_bytes


@dataclass(frozen=True)
class CalibrationStats:
    cases: int
    groups: int
    full_reads: int
    score_payload_bytes: int
    source_digest_bytes: int
    qualification_hash_bytes: int
    authority_enumerations: int
    logical_mask_bytes: int  # ephemeral packed masks only; Python overhead separate
    fit_ms: float
    order_search_ms: float


@dataclass(frozen=True,eq=False)
class ClauseOrderPolicy:
    bank_revision: int
    contract: tuple
    calibration_groups: tuple
    method_orders: tuple[tuple[str,tuple[int,...]],...]
    estimates: tuple[tuple[tuple[int,...],CostEstimate],...]
    stats: CalibrationStats
    issuer: object

    def order(self,method):
        x=dict(self.method_orders)
        if method not in x:raise ValueError('unknown/unavailable calibrated ordering method')
        return x[method]

    def estimate(self,order):return dict(self.estimates)[tuple(order)]


def predict_cost(profile,order):
    """Exact R05 scoring/hash traffic for exhaustive role-only CAL AND.

    First clause is a full role threshold scan. Later clauses score exactly
    the surviving prefix pages eligible under that clause's original ZAP.
    Because each clause requests exactly one canonical role, there are no
    data-dependent pair-operator branches in this calculation.
    """
    first=order[0];prefix=profile.hit_masks[first]
    score=profile.first_payload[first];digest=profile.first_digest[first];meta=profile.eligible_masks[first].bit_count()
    for i in order[1:]:
        meta+=prefix.bit_count();score+=(prefix&profile.eligible_masks[i]).bit_count()*profile.role_bytes[i]
        prefix&=profile.hit_masks[i]
    return CostEstimate(float(score),float(digest),float(prefix.bit_count()*profile.page_bytes),float(meta))


def _average(profiles,weights,order):
    x=[predict_cost(p,order) for p in profiles]
    return CostEstimate(*(sum(w*getattr(c,k) for w,c in zip(weights,x)) for k in CostEstimate.__dataclass_fields__))


def _ratio(cost,drop):return cost/drop if drop>0 else 0. if cost==0 else math.inf


def _conditional_greedy(profiles,weights,n,objective):
    """Group-weighted next expected cost per conditional candidate eliminated."""
    chosen=[];prefix=[p.all_mask for p in profiles]
    while len(chosen)<n:
        choices=[]
        for i in range(n):
            if i in chosen:continue
            immediate=0.;drop=0.
            for p,w,m in zip(profiles,weights,prefix):
                c=(p.first_payload[i]+(p.first_digest[i] if objective=='total' else 0)) if not chosen else (m&p.eligible_masks[i]).bit_count()*p.role_bytes[i]
                immediate+=w*c;drop+=w*(m.bit_count()-(m&p.hit_masks[i]).bit_count())
            choices.append((_ratio(immediate,drop),immediate,i))
        i=min(choices)[2];chosen.append(i);prefix=[m&p.hit_masks[i] for p,m in zip(profiles,prefix)]
    return tuple(chosen)


class OrderedConjunctiveSession(ConjunctiveSession):
    """Fit a temporary read-order policy from exact, independent CAL groups.

    Source revision, owner and clause structure are pinned. The policy never
    changes a clause, its ZAP activation, threshold or source geometry. For
    now reject mixed-pair masks: their per-candidate block traffic is not the
    exact role-only cost model. Existing R05 reads remain available unchanged.
    """
    def __init__(self, bank):
        super().__init__(bank);self._policies=weakref.WeakSet()

    def _contract(self,clauses):
        prepared=tuple(self._prepare_clause(c).stamp for c in clauses)
        for c,r in zip(clauses,prepared):
            if len(r.active_roles)!=1 or r.limit is not None or set(r.selected_zones)!=set(r.activation_zones):
                raise ValueError('ordering model requires exhaustive role-only full activation clauses')
        # Delta and cue may change by context; role/threshold/chart family
        # must match. Every actual activation is still validated separately.
        contract=(self.bank.layout,tuple((r.active_roles,r.threshold,c.chart.fingerprint if c.chart else None,c.phase_roles) for c,r in zip(clauses,prepared)))
        return contract,prepared

    def fit_order_policy(self,calibration_cases,groups,*,max_exhaustive=4,min_groups=3,max_mask_bytes=64*1024*1024):
        self._guard();start=time.perf_counter_ns();cases=tuple(tuple(c) for c in calibration_cases);groups=tuple(groups)
        if not cases or len(cases)!=len(groups):raise ValueError('one independent CAL group per case required')
        if type(min_groups) is not int or min_groups<2 or type(max_exhaustive) is not int or not 2<=max_exhaustive<=4:
            raise ValueError('bounded calibration groups/permutations')
        try:gc=Counter(groups)
        except TypeError as e:raise ValueError('CAL groups must be hashable identities') from e
        if len(gc)<min_groups:raise ValueError('insufficient independent CAL groups')
        n=len(cases[0])
        if not 2<=n<=8 or any(len(c)!=n for c in cases):raise ValueError('bounded fixed clause count')
        if type(max_mask_bytes) is not int or max_mask_bytes<1:raise ValueError('positive logical CAL mask byte budget required')
        required=len(cases)*(2*n+1)*((len(self._pages)+7)//8)
        if required>max_mask_bytes:raise MemoryError('CAL source mask budget exceeded before reading')
        expected,_=self._contract(cases[0]);page_index={p.key:i for i,p in enumerate(self._pages)};zone_mask={}
        for i,p in enumerate(self._pages):zone_mask[p.zone]=zone_mask.get(p.zone,0)|(1<<i)
        all_mask=(1<<len(self._pages))-1;profiles=[];scoring=digests=qualification=authority=reads=0
        for clauses,group in zip(cases,groups):
            contract,stamps=self._contract(clauses)
            if contract!=expected:raise ValueError('CAL clause contract changed')
            full=tuple(self.read(c.code,c.activation,active=c.active,threshold=c.threshold,limit=None,zones=c.zones,
                                 chart=c.chart,delta=c.delta,phase_roles=c.phase_roles) for c in clauses)
            if any(not r.complete_threshold_set for r in full):raise RuntimeError('CAL clause did not exhaust threshold set')
            if any(r.activation_pin!=st.activation_pin or r.oriented_sha!=st.oriented_sha for r,st in zip(full,stamps)):
                raise RuntimeError('CAL clause source/geometry changed')
            self.qualify_results(*full);authority+=1+sum(r.counts.page_authority_reads for r in full)
            qualification+=sum(h.page.payload.nbytes for h in {h.source:h for r in full for h in r.hits}.values())
            scoring+=sum(r.counts.payload_bytes_read for r in full);digests+=sum(r.counts.source_fingerprint_bytes for r in full);reads+=len(full)
            hits=[];eligible=[];role_bytes=[]
            for r in full:
                m=0;e=0
                for h in r.hits:
                    idx=page_index[h.page.key]
                    if self._pages[idx] is not h.page:raise RuntimeError('CAL source page identity changed')
                    m|=1<<idx
                for z in r.activation_zones:e|=zone_mask.get(z,0)
                if m&~e:raise RuntimeError('CAL hit outside authoritative zones')
                rb=self.bank.layout.roles[r.active_roles[0]]*4
                if r.counts.payload_bytes_read!=e.bit_count()*rb:raise RuntimeError('CAL role scoring model mismatch')
                hits.append(m);eligible.append(e);role_bytes.append(rb)
            profiles.append(_CaseProfile(tuple(hits),tuple(eligible),tuple(role_bytes),tuple(r.counts.payload_bytes_read for r in full),
                            tuple(r.counts.source_fingerprint_bytes for r in full),all_mask,self.bank.layout.width*4,group))
        weights=[1./(len(gc)*gc[p.group]) for p in profiles];t=time.perf_counter_ns()
        marginal=tuple(sorted(range(n),key=lambda i:(sum(w*p.hit_masks[i].bit_count() for p,w in zip(profiles,weights)),i)))
        def independent(i,objective):
            cost=sum(w*(p.first_payload[i]+(p.first_digest[i] if objective=='total' else 0)) for p,w in zip(profiles,weights))
            drop=sum(w*(p.all_mask.bit_count()-p.hit_masks[i].bit_count()) for p,w in zip(profiles,weights))
            return (_ratio(cost,drop),cost,i)
        methods={'natural':tuple(range(n)),'reverse':tuple(reversed(range(n))),'marginal':marginal,
                 'independent-score':tuple(sorted(range(n),key=lambda i:independent(i,'score'))),
                 'independent-total':tuple(sorted(range(n),key=lambda i:independent(i,'total'))),
                 'greedy-score':_conditional_greedy(profiles,weights,n,'score'),
                 'greedy-total':_conditional_greedy(profiles,weights,n,'total')}
        if n<=max_exhaustive:
            orders=tuple(permutations(range(n)));costs={o:_average(profiles,weights,o) for o in orders}
            methods['exhaustive-score']=min(orders,key=lambda o:(costs[o].score_bytes,o))
            methods['exhaustive-total']=min(orders,key=lambda o:(costs[o].total_bytes,o))
        else:costs={o:_average(profiles,weights,o) for o in set(methods.values())}
        search_ms=(time.perf_counter_ns()-t)/1e6
        mask_bytes=required
        stats=CalibrationStats(len(profiles),len(gc),reads,scoring,digests,qualification,authority,mask_bytes,(time.perf_counter_ns()-start)/1e6,search_ms)
        policy=ClauseOrderPolicy(self.revision,expected,tuple(sorted(gc,key=repr)),tuple(methods.items()),tuple(sorted(costs.items())),stats,self._issuer)
        self._guard();self._policies.add(policy);return policy

    def ordered_clauses(self,policy,clauses,*,method='greedy-score',held_group=None):
        self._guard()
        if not isinstance(policy,ClauseOrderPolicy) or policy not in self._policies or policy.issuer is not self._issuer or policy.bank_revision!=self.revision:
            raise ValueError('foreign or stale clause order policy')
        if held_group is not None and held_group in policy.calibration_groups:
            raise ValueError('HELD group overlaps CAL')
        clauses=tuple(clauses);c,_=self._contract(clauses)
        if c!=policy.contract:raise ValueError('held clause contract differs from CAL')
        return tuple(clauses[i] for i in policy.order(method))

    def read_ordered(self,policy,clauses,*,method='greedy-score',held_group=None):
        return self.read_conjunction(self.ordered_clauses(policy,clauses,method=method,held_group=held_group))
