"""One-packet exact cap-aware promotion planner; no source value cache."""
from collections import Counter,OrderedDict
from fractions import Fraction
from hashlib import sha256
from time import perf_counter_ns
from ..hkb.contract import require,encode
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_persistent_shared_jan01.gate import combined_cost
from ..purple_shared_basis_jan01.codec import LATTICE
from ..purple_native_adic_source_jan01.memory import TransportPage,TransportMemory
RESERVE=16<<10
DP_CAP=8192
DP_PAGES=64
def H(v):return sha256(encode(v)).digest()
class Meta:
    """Bounded digest/count demand and exact size metadata only, never packet/y."""
    def __init__(self):
        self.cap=RESERVE;self.demand=OrderedDict();self.sizes=OrderedDict();self.seq=0;self.stats=Counter()
    def actual(self):return heap(self)
    def trim(self):
        while len(self.demand)>64:self.demand.popitem(last=False);self.stats['demand_evict']+=1
        while len(self.sizes)>64:self.sizes.popitem(last=False);self.stats['size_evict']+=1
        while self.actual()>self.cap:
            if self.sizes and (len(self.sizes)>=len(self.demand)//2 or not self.demand):self.sizes.popitem(last=False);self.stats['size_evict']+=1
            elif self.demand:self.demand.popitem(last=False);self.stats['demand_evict']+=1
            else:raise ValueError('planner metadata hard cap')
        require(self.cap==RESERVE and self.actual()<=RESERVE,'fixed planner metadata budget')
    def touch(self,m,keys):
        # Actual request metadata before outcome; no source lookup/field read.
        self.seq+=1
        for k in dict.fromkeys(keys):
            if k not in m._index:continue
            key=H(k);old=self.demand.pop(key,None);n=1 if old is None else min(128,1+(old[0]>>min(7,(self.seq-old[1])//8)));self.demand[key]=(n,self.seq)
        self.stats['batches']+=1;self.trim()
    def heat(self,p):
        n=0
        for s in p.slots:
            old=self.demand.get(H(s.key))
            if old:n+=old[0]>>min(7,(self.seq-old[1])//8)
        return n
    def utility(self,p,policy):
        active=sum(p.metadata(policy)[2]);return (1+self.heat(p))*(1+p.width//256+active//32)
    def key(self,p,policy,d):
        ids=set(p.metadata(policy)[0]);deps=tuple((i,v)for i,v in d if i in ids);return H([p.seal,deps])
    def lookup(self,p,policy,d):
        k=self.key(p,policy,d);v=self.sizes.get(k)
        if v is not None and (p.kind,len(p.packet))in v:
            self.sizes.move_to_end(k);self.stats['size_hits']+=1;return k,v
        self.stats['size_misses']+=1;return k,None
    def remember(self,k,v):
        require(type(k)is bytes and len(k)==32 and type(v)is tuple and len(v)==2 and all(type(x)is tuple and len(x)==2 and type(x[0])is str and type(x[1])is int and x[1]>=0 for x in v),'size-only planner metadata');self.sizes[k]=v;self.sizes.move_to_end(k);self.trim()
    def accounting(self):return dict(self.stats,demand=len(self.demand),sizes=len(self.sizes),actual=self.actual(),charged=self.cap)
def choose_indices(costs,utilities,reuse,slack):
    """Exact 0/1 utility knapsack within bounded small slack, deterministic greedy else."""
    require(type(slack)is int and len(costs)==len(utilities)==len(reuse)and all(type(x)is int and x>=0 for x in costs)and all(type(x)is int and x>0 for x in utilities),'bounded promotion costs')
    if slack<0:return frozenset(),'min_pending',0
    free={i for i,c in enumerate(costs)if c==0};others=[i for i,c in enumerate(costs)if c>0]
    if sum(costs)<=slack:return frozenset(range(len(costs))),'all_fast',0
    if slack<=DP_CAP and len(others)<=DP_PAGES:
        dp=[None]*(slack+1);dp[0]=(0,0,0)
        for i in others:
            c=costs[i]
            if c>slack:continue
            for b in range(slack,c-1,-1):
                old=dp[b-c]
                if old is None:continue
                q=(old[0]+utilities[i],old[1]+int(reuse[i]),old[2]|(1<<i));prev=dp[b]
                if prev is None or(q[0],q[1],-q[2])>(prev[0],prev[1],-prev[2]):dp[b]=q
        b,q=max(((b,q)for b,q in enumerate(dp)if q is not None),key=lambda z:(z[1][0],z[1][1],-z[0],-z[1][2]))
        chosen=free|{i for i in others if(q[2]>>i)&1};return frozenset(chosen),'exact_dp',heap(dp)
    order=sorted(others,key=lambda i:(-Fraction(utilities[i],costs[i]),-int(reuse[i]),costs[i],i));chosen=free
    for i in order:
        if costs[i]<=slack:chosen.add(i);slack-=costs[i]
    return frozenset(chosen),'bounded_greedy',heap(order)
def descriptor(p):return(p.kind,len(p.packet))
def exact_alternative(p,m,method,stats,work):
    # Original independent canonical Page proof before any alternative.
    original=p.restore(m.policy,m.templates,'native',stats,work)
    q=TransportPage.make(original,m.policy,m.templates,method,stats,'native',work)
    require(q.seal==p.seal and q.slots==p.slots and q.meta==p.meta and q.original_bytes==p.original_bytes,'exact original immutable Page identity')
    return p if q.auth_pin==p.auth_pin else q
def plan(m,root,inc,cap,meta,stats,work):
    require(type(m)is TransportMemory and m.content_current()and type(meta)is Meta and meta.cap==RESERVE and m.current(),'exact current source candidate')
    t=perf_counter_ns();base=combined_cost(m,inc,root)['combined'];pairs={};values=[];costs=[];utilities=[];reuse=[];stats['planner_calls']+=1
    for i,p in enumerate(m.pages):
        if p.mode!=LATTICE:
            v=(descriptor(p),descriptor(p));values.append(v);costs.append(0);utilities.append(meta.utility(p,m.policy));reuse.append(True);continue
        key,v=meta.lookup(p,m.policy,m.templates)
        if v is None:
            # Existing adic8 is the deterministic minimum from adic encoder;
            # other kinds might be a promoted packet, so evaluate both.
            c=p if p.kind=='adic8'else exact_alternative(p,m,'adic',stats,work)
            f=exact_alternative(p,m,'geo',stats,work);v=(descriptor(c),descriptor(f));require(v[0][1]<=v[1][1],'minimum compact packet vs fast');pairs[i]=(c,f);meta.remember(key,v)
        values.append(v);costs.append(v[1][1]-v[0][1]);utilities.append(meta.utility(p,m.policy));reuse.append(descriptor(p)==v[1]);require(costs[-1]>=0,'exact packet size order')
    minbase=base+sum(v[0][1]-len(p.packet)for p,v in zip(m.pages,values));slack=cap-minbase
    selected,algorithm,scratch=choose_indices(costs,utilities,reuse,slack);stats['planner_'+algorithm]+=1
    temporary=heap((pairs,values,costs,utilities,reuse,selected))+scratch;stats['planner_work_peak']=max(stats['planner_work_peak'],temporary);require(temporary<=work,'bounded planner temporary work')
    out=[];promoted=demoted=unchanged=0;hot_fast=hot_total=0
    for i,p in enumerate(m.pages):
        fast=i in selected;target=values[i][int(fast)];heat=meta.heat(p);hot_total+=heat;hot_fast+=heat if fast else 0
        if descriptor(p)==target:q=p;unchanged+=1
        elif i in pairs:q=pairs[i][int(fast)]
        else:q=exact_alternative(p,m,'geo'if fast else'adic',stats,work)
        require(descriptor(q)==target and q.seal==p.seal and q.slots==p.slots and q.meta==p.meta,'exact planned deterministic packet')
        if q is not p:promoted+=int(target==values[i][1]);demoted+=int(target==values[i][0])
        out.append(q)
    z=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,tuple(out));expected=minbase+sum(costs[i]for i in selected);actual=combined_cost(z,inc,root)['combined'];require(z.generation==m.generation and actual==expected and(actual<=cap if slack>=0 else actual==minbase),'exact combined wire cap projection')
    meta.trim();stats['planner_promotions']+=promoted;stats['planner_demotions']+=demoted;stats['planner_ns']+=perf_counter_ns()-t
    return z,dict(planner_min=minbase,planner_slack=slack,planner_actual=actual,planner_algorithm=algorithm,planner_promotions=promoted,planner_demotions=demoted,planner_unchanged=unchanged,planner_selected_fast=len(selected),planner_heat_fast=hot_fast,planner_heat_total=hot_total,planner_costs=tuple(costs),planner_utility=tuple(utilities))
