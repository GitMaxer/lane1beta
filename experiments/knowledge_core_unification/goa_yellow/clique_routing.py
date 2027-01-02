"""Objective-specific selective clique solver routing and metered receipt checks.

Only explicit query-local fact compatibility/forbidden adjacency is read. No
entity-distance graph, HKB store, semantic intent inference or fact assertion.
The pairwise table is a numeric aggregate with zero fee when disabled offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from math import isfinite


class Cutoff(Exception): pass


class Meter:
    def __init__(self,budget,n):
        if type(budget)is not int or budget<0:raise ValueError("nonnegative integer cap")
        self.budget=budget;self.work=0;self.words=max(1,(n+63)//64)
    def pay(self,scalar=0,bitops=0):
        cost=scalar+bitops*self.words
        if self.work+cost>self.budget:raise Cutoff
        self.work+=cost


def bits(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask^=b


@dataclass(frozen=True)
class WitnessCheck:
    valid:bool
    complete:bool
    work:int
    mask:int=0


def witness_reserve(n):
    # Mapping build plus at most n identity/mask operations and n row checks.
    words=max(1,(n+63)//64)
    return 4+n+n*(3+5*words)


def verify_witness_metered(graph,witness,budget):
    m=Meter(budget,graph.size);mask=0
    try:
        m.pay(4+graph.size)
        if type(witness)is not tuple or len(witness)>graph.size:return WitnessCheck(False,True,m.work)
        lookup={v:i for i,v in enumerate(graph.ids)}
        for key in witness:
            m.pay(2,2)
            if type(key)is not str or key not in lookup:return WitnessCheck(False,True,m.work)
            bit=1<<lookup[key]
            if mask&bit:return WitnessCheck(False,True,m.work)
            mask|=bit
        for v in bits(mask):
            m.pay(1,3)
            other=mask&~(1<<v)
            if other&~graph.rows[v] or other&graph.forbidden[v]:return WitnessCheck(False,True,m.work)
        return WitnessCheck(True,True,m.work,mask)
    except Cutoff:
        return WitnessCheck(False,False,m.work)


@dataclass(frozen=True)
class BoundCheck:
    valid:bool
    complete:bool
    upper:int|None
    work:int


def _check_coloring(graph,m,mask,classes):
    covered=0
    for cls in classes:
        m.pay(1,3)
        if type(cls)is not int or not cls or cls&~mask or cls&covered:return None
        for v in bits(cls):
            m.pay(1,2)
            if graph.rows[v]&cls:return None
        covered|=cls
    m.pay(1,1)
    return len(classes) if covered==mask else None


def _check_groups(graph,m,groups,allowed):
    used=0
    for group in groups:
        m.pay(1)
        if type(group)is not tuple or len(group)<2:return None
        joined=0
        for bucket in group:
            m.pay(1,3)
            if type(bucket)is not int or not bucket or bucket&~allowed or bucket&(used|joined):return None
            joined|=bucket
        for bucket in group:
            m.pay(1,1)
            other=joined^bucket
            for v in bits(bucket):
                m.pay(1,2)
                if other&~graph.forbidden[v]:return None
        m.pay(1,1);used|=joined
    return used


def _group_cap(m,mask,groups,used):
    m.pay(1,2)
    upper=(mask&~used).bit_count()
    for group in groups:
        maximum=0
        for bucket in group:
            m.pay(1,2)
            maximum=max(maximum,(mask&bucket).bit_count())
        upper+=maximum
    return upper


def verify_root_bound_metered(graph,result,witness_mask,budget):
    """Independently verify the root elimination/color/forbidden-group upper.

    Does not trust branch-completion flags. A valid upper can exceed the
    incumbent; equality only is an independently checkable maximum.
    """
    m=Meter(budget,graph.size)
    try:
        m.pay(4,1)
        count=witness_mask.bit_count();p=result.proof
        if type(p.floor)is not int or not 0<=p.floor<=count:return BoundCheck(False,True,None,m.work)
        remaining=graph.all_vertices
        if type(p.elimination_rounds)is not tuple or len(p.elimination_rounds)>graph.size:return BoundCheck(False,True,None,m.work)
        for mask in p.elimination_rounds:
            m.pay(1,3)
            if type(mask)is not int or not mask or mask&~remaining:return BoundCheck(False,True,None,m.work)
            for v in bits(mask):
                m.pay(1,2)
                if (graph.rows[v]&remaining).bit_count()>=p.floor:return BoundCheck(False,True,None,m.work)
            m.pay(1,1);remaining&=~mask
        m.pay(1,1);upper=remaining.bit_count()
        if type(p.color_order)is not tuple or type(p.color_bounds)is not tuple or len(p.color_order)!=len(p.color_bounds):
            return BoundCheck(False,True,None,m.work)
        if p.color_order:
            cls=[];prev=0;seen=0
            for v,c in zip(p.color_order,p.color_bounds):
                m.pay(2,3)
                if type(v)is not int or not 0<=v<graph.size or type(c)is not int or c<1 or c<prev or c>prev+1:
                    return BoundCheck(False,True,None,m.work)
                bit=1<<v
                if seen&bit:return BoundCheck(False,True,None,m.work)
                seen|=bit
                if c>prev:cls.append(0)
                cls[-1]|=bit;prev=c
            bound=_check_coloring(graph,m,remaining,tuple(cls))
            if bound is None:return BoundCheck(False,True,None,m.work)
            upper=min(upper,bound)
        if p.active_groups:
            used=_check_groups(graph,m,p.active_groups,remaining)
            if used is None:return BoundCheck(False,True,None,m.work)
            upper=min(upper,_group_cap(m,remaining,p.active_groups,used))
        upper=max(p.floor,upper)
        m.pay(2)
        return BoundCheck(upper==result.independent_upper and count<=upper,True,upper,m.work)
    except Cutoff:
        return BoundCheck(False,False,None,m.work)


def _ids_mask(graph,m,ids,lookup):
    mask=0
    if type(ids)is not tuple:return None
    for key in ids:
        m.pay(2,2)
        if type(key)is not str or key not in lookup:return None
        bit=1<<lookup[key]
        if mask&bit:return None
        mask|=bit
    return mask


def verify_component_bound_metered(graph,result,witness_mask,budget):
    """Independent component/color/functional-bound receipt check under cap."""
    m=Meter(budget,graph.size)
    try:
        m.pay(4+graph.size,1)
        count=witness_mask.bit_count();lookup={v:i for i,v in enumerate(graph.ids)}
        if not result.partition_complete:
            return BoundCheck(result.independent_upper==graph.size,True,graph.size,m.work)
        masks=[];covered=0
        for b in result.bounds:
            mask=_ids_mask(graph,m,b.vertices,lookup)
            m.pay(1,3)
            if mask is None or not mask or mask&covered:return BoundCheck(False,True,None,m.work)
            covered|=mask
            for v in bits(mask):
                m.pay(1,2)
                if graph.rows[v]&~mask:return BoundCheck(False,True,None,m.work)
            masks.append(mask)
        if covered!=graph.all_vertices:return BoundCheck(False,True,None,m.work)
        groups=[]
        for group in result.verified_groups:
            g=[]
            for ids in group:
                mask=_ids_mask(graph,m,ids,lookup)
                if mask is None:return BoundCheck(False,True,None,m.work)
                g.append(mask)
            groups.append(tuple(g))
        groups=tuple(groups)
        used=_check_groups(graph,m,groups,graph.all_vertices)
        if used is None:return BoundCheck(False,True,None,m.work)
        upper=0
        for b,mask in zip(result.bounds,masks):
            m.pay(1,1);local=mask.bit_count()
            if b.colors:
                classes=[]
                for ids in b.colors:
                    cls=_ids_mask(graph,m,ids,lookup)
                    if cls is None:return BoundCheck(False,True,None,m.work)
                    classes.append(cls)
                bound=_check_coloring(graph,m,mask,tuple(classes))
                if bound is None:return BoundCheck(False,True,None,m.work)
                local=min(local,bound)
            if b.group_upper is not None:
                cap=_group_cap(m,mask,groups,used)
                if cap!=b.group_upper:return BoundCheck(False,True,None,m.work)
                local=min(local,cap)
            upper=max(upper,local)
        m.pay(2)
        return BoundCheck(upper==result.independent_upper and count<=upper,True,upper,m.work)
    except Cutoff:
        return BoundCheck(False,False,None,m.work)


@dataclass(frozen=True)
class CliqueContext:
    n:int
    edge_twice:int
    forbidden_twice:int
    min_degree:int
    max_degree:int
    isolated:int
    remaining:int
    def keys(self):
        base=max(1,self.n*(self.n-1))
        density=min(3,4*self.edge_twice//base)
        conflicts=min(3,4*self.forbidden_twice//base)
        size=0 if self.n<=10 else 1 if self.n<=16 else 2 if self.n<=24 else 3
        spread=0 if self.max_degree-self.min_degree<=2 else 1 if self.max_degree-self.min_degree<=6 else 2
        # Remaining work normalized by graph size, no oracle optimum inserted.
        unit=max(1,self.n)
        cap=0 if self.remaining<16*unit else 1 if self.remaining<48*unit else 2 if self.remaining<128*unit else 3
        return ((2,size,density,conflicts,spread,int(bool(self.isolated)),cap),
                (1,size,density,int(bool(self.forbidden_twice)),cap),
                (0,density,cap))


def feature_fee(n):
    # Two row popcounts + bounded min/max/sum/isolated bookkeeping per vertex.
    return n*(2*max(1,(n+63)//64)+5)+4


def context_from_graph(graph,remaining):
    degrees=tuple(row.bit_count()for row in graph.rows)
    return CliqueContext(graph.size,sum(degrees),sum(row.bit_count()for row in graph.forbidden),
                         min(degrees,default=0),max(degrees,default=0),sum(d==0 for d in degrees),remaining)


@dataclass(frozen=True)
class Pair:
    group:str
    context:CliqueContext
    alternative:str
    quality_delta:float
    utility_delta:float
    def __post_init__(self):
        if not self.group or not self.alternative or not isinstance(self.context,CliqueContext):raise ValueError("typed pair")
        if not isfinite(self.quality_delta)or not -1<=self.quality_delta<=1 or not isfinite(self.utility_delta)or not -1.1<=self.utility_delta<=1.1:
            raise ValueError("invalid feedback delta")


@dataclass(frozen=True)
class Bucket:
    key:tuple
    mean:tuple[str,...]
    safe:tuple[str,...]


@dataclass(frozen=True)
class CliqueSwitch:
    anchor:str
    buckets:tuple[Bucket,...]
    supported:int
    positives:int
    safe_positives:int
    lookup:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        object.__setattr__(self,"lookup",MappingProxyType({b.key:b for b in self.buckets}))
    @classmethod
    def fit(cls,anchor,rows,*,min_rows=8,min_groups=3,min_gain=.005):
        grouped={}
        for r in rows:
            if r.alternative==anchor:continue
            for key in r.context.keys():
                grouped.setdefault(key,{}).setdefault(r.alternative,{}).setdefault(r.group,[]).append(r)
        buckets=[];supported=positives=safe_positives=0
        for key,alts in grouped.items():
            mean=[];safe=[]
            for alt,groups in alts.items():
                if len(groups)<min_groups or sum(map(len,groups.values()))<min_rows:continue
                supported+=1
                q=[sum(r.quality_delta for r in rs)/len(rs)for rs in groups.values()]
                u=[sum(r.utility_delta for r in rs)/len(rs)for rs in groups.values()]
                if sum(q)/len(q)>=-1e-12 and sum(u)/len(u)>=min_gain:
                    mean.append((sum(u)/len(u),alt))
                if min(q)>=-1e-12 and min(u)>=min_gain and all(r.quality_delta>=-1e-12 for rs in groups.values()for r in rs):
                    safe.append((min(u),alt))
            positives+=len(mean);safe_positives+=len(safe)
            if mean or safe:buckets.append(Bucket(key,tuple(a for _,a in sorted(mean,key=lambda t:(-t[0],t[1]))),
                                                   tuple(a for _,a in sorted(safe,key=lambda t:(-t[0],t[1])))))
        return cls(anchor,tuple(sorted(buckets,key=lambda b:b.key)),supported,positives,safe_positives)
    def active(self,robust):
        return any(b.safe if robust else b.mean for b in self.buckets)
    def choose(self,context,robust):
        for i,key in enumerate(context.keys(),1):
            b=self.lookup.get(key)
            if b:
                options=b.safe if robust else b.mean
                if options:return options[0],i
        return self.anchor,3
    def filtered(self,allowed):
        return CliqueSwitch(self.anchor,tuple(Bucket(b.key,b.mean,tuple(a for a in b.safe if a in allowed))for b in self.buckets),
                            self.supported,self.positives,sum(a in allowed for b in self.buckets for a in b.safe))


def calibrate(table,rows):
    groups={}
    for r in rows:
        a,_=table.choose(r.context,True)
        if a==r.alternative and a!=table.anchor:groups.setdefault(a,[]).append(r)
    return frozenset(a for a,rs in groups.items() if len(rs)>=4 and len({r.group for r in rs})>=2 and
                     all(r.quality_delta>=-1e-12 for r in rs) and sum(r.utility_delta for r in rs)>0)
