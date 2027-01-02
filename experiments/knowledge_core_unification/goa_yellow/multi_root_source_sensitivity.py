"""Finite single-source-label exclusion sensitivity over current typed roots.

Exact current strict unfiltered right-regular root batch first. Each scenario
excludes one explicit source label from observed rows (optionally also law
source declarations). Not source independence, minimal cuts, HKB deletion,
negative evidence or empirical support. Source-scenario masks propagate
backward from actual accepting seeds through current typed product states;
root identity remains separate. Current ordered actual source witnesses form
a strictly ranked suffix DAG. An independent forward root×scenario mask
closure and exact source receipt replay verify the entire requested output.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from .proofs import Query,Receipt,MAX_WORK
from .law_catalog import CatalogBudget,CatalogPin
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .regular_recursive import ProductState,ObservedHop,_Ineligible
from .multi_root_regular import (_Multi,_queries,_bits,MultiRootRegularResult,verify_multi_root_regular)
from .regular_why_not import _Meter

@dataclass(frozen=True)
class SourceSensitivityBudget:
    max_sources:int=64
    max_expansion:int=262144
    max_groups:int=32768
    max_output:int=32768
    max_rank:int=4096
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()) or self.max_sources>128 or self.max_expansion>524288 or self.max_groups>131072 or self.max_output>131072 or self.max_rank>4096:raise ValueError('invalid source sensitivity caps')

@dataclass(frozen=True)
class SourceWitnessGroup:
    state:ProductState
    object:str
    scenarios:int
    rank:int
    production:str|None=None
    hops:tuple[ObservedHop,...]=()
    guard:ObservedHop|None=None
    observed:Receipt|None=None
    child:int|None=None

@dataclass(frozen=True)
class SourceRootValue:
    object:str
    observed:int
    conditional:int

@dataclass(frozen=True)
class SourceRootOutcome:
    query:Query
    values:tuple[SourceRootValue,...]
    statuses:tuple[str,...]

@dataclass(frozen=True)
class MultiRootSourceResult:
    pin:CatalogPin
    queries:tuple[Query,...]
    labels:tuple[str,...]
    policy:str
    base:MultiRootRegularResult
    outcomes:tuple[SourceRootOutcome,...]
    groups:tuple[SourceWitnessGroup,...]
    method:str
    complete:bool
    hkb_support_qualified:bool=False
    source_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class MultiRootSourceCertified:
    status:str
    reason:str
    result:MultiRootSourceResult|None
    work:int
    base_work:int
    read_work:int
    verification_work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    verification_mode:str='plain'
    quotient_stats:object|None=None

@dataclass(frozen=True)
class MultiRootSourceVerification:
    ok:bool
    reason:str
    work:int
    verification_mode:str='plain'
    quotient_stats:object|None=None

@dataclass(frozen=True)
class SelectedSourceWitness:
    query:Query
    target:str
    excluded_label:str
    steps:tuple[SourceWitnessGroup,...]
    work:int
    complete:bool
    reason:str
    execution_permitted:bool=False
    write_permitted:bool=False


def _text(x):return type(x) is str and 0<len(x)<=256 and bool(x.strip()) and '\x00' not in x

def _input(queries,labels,policy,b):
    _queries(queries)
    if type(labels) is not tuple or not 1<=len(labels)<=b.max_sources or not all(_text(x) for x in labels) or len(set(labels))!=len(labels):raise _Refuse('explicit_distinct_bounded_source_labels_required')
    if type(policy) is not str or policy not in ('observations_only','observations_and_declared_law_sources'):raise _Refuse('explicit_source_policy_required')

class _Source:
    def __init__(self,e,labels,policy,b):
        self.e=e;self.labels=labels;self.policy=policy;self.b=b;self.word=max(1,(len(labels)+63)//64);self.all=(1<<len(labels))-1;self.bits={v:1<<i for i,v in enumerate(labels)};self.expansion=0;self.charge(len(labels));self.observed={};self.src_slots={};self.path_cache={};self.law_mask={}
        for p in e.productions:
            l=e.actual_laws[p.key];m=self.all
            if policy=='observations_and_declared_law_sources':
                for g in l.sources:self.charge(self.word);m&=~self.bits.get(g,0)
            self.law_mask[p.key]=m;self.charge()
    def charge(self,n=1):self.e.charge(n)
    def tick(self,n=1):
        self.charge(n)
        if n>self.b.max_expansion-self.expansion:raise _Stop('source_expansion_limit')
        self.expansion+=n
    def raw(self,a,p):
        self.charge();key=a,p
        if key not in self.e.slots:raise _Refuse('source_path_outside_unfiltered_demand')
        return self.e.slots[key]
    def availability(self,rs):
        # Single-label exclusion: an observed endpoint with ≥2 distinct
        # labels survives every scenario. At most two chosen receipts suffice.
        first=rs[0];bad=self.bits.get(first.source,0);m=self.all&~bad;self.charge(self.word);out=[]
        if m:out.append((m,first))
        if bad:
            for r in rs[1:]:
                self.charge()
                if r.source!=first.source:out.append((bad,r));break
        return tuple(out)
    def slot_groups(self,a,p):
        key=a,p;self.charge()
        if key not in self.src_slots:
            data={}
            for v,rs in self.raw(a,p).items():self.tick();data[v]=self.availability(rs)
            self.src_slots[key]=data
        return self.src_slots[key]
    def paths(self,a,roles):
        self.charge(1+len(roles));key=a,roles
        if key in self.path_cache:return self.path_cache[key]
        frontier={a:[(self.all,())]}
        for p in roles:
            nxt={};seen={}
            for u,paths in frontier.items():
                for v,groups in self.slot_groups(u,p).items():
                    for bm,hops in paths:
                        for gm,r in groups:
                            self.tick(self.word);fresh=(bm&gm)&~seen.get(v,0)
                            if not fresh:continue
                            self.tick(1+len(hops));nxt.setdefault(v,[]).append((fresh,hops+(ObservedHop(u,p,v,(r,)),)));seen[v]=seen.get(v,0)|fresh
            frontier=nxt
            if not frontier:break
        self.path_cache[key]=frontier;return frontier
    def producer_graph(self,states):
        accept={};trans={};reverse=defaultdict(list)
        for x in states:
            self.tick();seeds={};edges={};seen_a={};seen_e={};direct={}
            for v,groups in self.slot_groups(x.subject,x.predicate).items():
                for mask,r in groups:
                    self.tick(self.word);seeds.setdefault(v,[]).append((mask,None,(),None,r));seen_a[v]=seen_a.get(v,0)|mask;direct[v]=direct.get(v,0)|mask
            self.observed[x]=direct
            for p in self.e.by[x.predicate]:
                lm=self.law_mask[p.key]
                if not lm:continue
                if p.guard:
                    gp,gv=p.guard;gs=tuple((m,ObservedHop(x.subject,gp,gv,(r,))) for m,r in self.slot_groups(x.subject,gp).get(gv,()))
                else:gs=((self.all,None),)
                if not gs:continue
                for v,groups in self.paths(x.subject,p.prefix).items():
                    y=ProductState(v,p.tail) if p.tail is not None else v
                    target,seen=(edges,seen_e) if p.tail is not None else (seeds,seen_a)
                    for mask,hops in groups:
                        for gm,g in gs:
                            self.tick(self.word);f=(mask&gm&lm)&~seen.get(y,0)
                            if not f:continue
                            self.tick(1+len(hops));target.setdefault(y,[]).append((f,p.key,hops,g,None));seen[y]=seen.get(y,0)|f
            accept[x]=seeds;trans[x]=edges
            for y,groups in edges.items():
                if y not in states:raise _Refuse('source_transition_outside_unfiltered_reach')
                for g in groups:self.tick();reverse[y].append((x,g))
        return accept,trans,reverse

class _Dag:
    def __init__(self,s):self.s=s;self.groups=[];self.seen=defaultdict(int);self.intern={};self.todo=deque();self.by_state=defaultdict(dict);self.indices=defaultdict(list)
    def add(self,x,v,mask,rank,p,hops,g,r,child,*,propagate=True):
        s=self.s;s.tick(s.word);fresh=mask&~self.seen[x,v]
        if not fresh:return None
        if rank>s.b.max_rank:raise _Stop('source_rank_limit')
        k=(x,v,rank,p,hops,g,r,child);s.charge(1+len(hops)+int(g is not None)+int(r is not None));i=self.intern.get(k)
        if i is None:
            if len(self.groups)>=s.b.max_groups:raise _Stop('source_witness_group_limit')
            i=len(self.groups);self.intern[k]=i;self.groups.append(SourceWitnessGroup(x,v,fresh,rank,p,hops,g,r,child));self.indices[x,v].append(i)
        else:self.groups[i]=replace(self.groups[i],scenarios=self.groups[i].scenarios|fresh);s.charge(s.word)
        self.seen[x,v]|=fresh;self.by_state[x][v]=self.seen[x,v]
        if propagate:self.todo.append((i,fresh))
        return i
    def reverse(self,accept,reverse,method):
        s=self.s
        for segment in ((s.all,) if method=='reverse' else tuple(1<<i for i in range(len(s.labels)))):
            # Direct observed acceptance is always selected before terminal
            # law alternatives at a state, so surviving root direct receipts
            # never get replaced by a conditional witness.
            for x,seeds in accept.items():
                for v,gs in seeds.items():
                    for mask,p,hops,g,r in gs:
                        s.tick(s.word);f=mask&segment
                        if f:self.add(x,v,f,int(p is not None),p,hops,g,r,None)
            while self.todo:
                i,f=self.todo.popleft();child=self.groups[i];s.tick()
                for parent,(mask,p,hops,g,_) in reverse.get(child.state,()):
                    s.tick(s.word);m=f&mask
                    if m:self.add(parent,child.object,m,child.rank+1,p,hops,g,None,i)
        return self.outcomes()
    def forward_control(self,accept,trans,method):
        s=self.s;roots=tuple(ProductState(q.subject,q.predicate) for q in s.e.queries);rw=max(1,(len(roots)+63)//64)
        def existing(x,v,bit):
            for i in self.indices[x,v]:
                s.charge(s.word)
                if self.groups[i].scenarios&bit:return i
            return None
        def terminal(x,v,bit,desc):
            # Always prefer exact surviving direct local receipt where one
            # exists, so root observed status has a direct actual witness.
            for m,p,hs,g,r in accept[x].get(v,()):
                s.charge(s.word)
                if m&bit and p is None:desc=(m,p,hs,g,r);break
            i=existing(x,v,bit)
            if i is not None:return i
            _,p,hs,g,r=desc
            return self.add(x,v,bit,int(p is not None),p,hs,g,r,None,propagate=False)
        def emit(k,v,x,desc,parents,bit):
            i=terminal(x,v,bit,desc)
            while x!=roots[k]:
                s.tick();parent,step=parents[x,k];old=existing(parent,v,bit)
                if old is not None:i=old;x=parent;continue
                direct=None
                for m,p,hs,g,r in accept[parent].get(v,()):
                    s.charge(s.word)
                    if m&bit and p is None:direct=(m,p,hs,g,r);break
                if direct is not None:i=terminal(parent,v,bit,direct)
                else:
                    _,p,hs,g,_=step;i=self.add(parent,v,bit,self.groups[i].rank+1,p,hs,g,None,i,propagate=False)
                x=parent
        for j in range(len(s.labels)):
            bit=1<<j
            # Strong separate scenario-first current multi-root BFS shares
            # actual graph and root mask transitions. Scalar mode instead
            # repeats each explicit root×scenario while reusing same graph.
            batches=(tuple(range(len(roots))),) if method=='scenario_forward' else tuple((i,) for i in range(len(roots)))
            for batch in batches:
                front={};seen={};parents={};answers={};s.charge(len(batch))
                for i in batch:front[roots[i]]=1<<i;seen[roots[i]]=1<<i
                while front:
                    nxt={}
                    for x,rm in front.items():
                        s.tick(rw)
                        for v,gs in accept[x].items():
                            for desc in gs:
                                s.tick(s.word)
                                if not desc[0]&bit:continue
                                fresh=rm&~answers.get(v,0);s.tick(rw);answers[v]=answers.get(v,0)|fresh
                                for k in _bits(fresh):s.tick();emit(k,v,x,desc,parents,bit)
                                break
                        for y,gs in trans[x].items():
                            for desc in gs:
                                s.tick(s.word)
                                if not desc[0]&bit:continue
                                fresh=rm&~seen.get(y,0);s.tick(rw)
                                if fresh:
                                    seen[y]=seen.get(y,0)|fresh;nxt[y]=nxt.get(y,0)|fresh
                                    for k in _bits(fresh):s.tick();parents[y,k]=(x,desc)
                                break
                    front=nxt
        return self.outcomes()
    def outcomes(self):
        s=self.s;out=[];total=0
        for q in s.e.queries:
            x=ProductState(q.subject,q.predicate);vals=[];facts=cond=0;table=self.by_state[x];s.charge(len(table)*(1+len(table).bit_length()))
            for v,m in sorted(table.items()):
                s.tick(s.word);ob=m&s.observed[x].get(v,0);co=m&~ob;facts|=ob;cond|=co;vals.append(SourceRootValue(v,ob,co));total+=m.bit_count()
                if total>s.b.max_output:raise _Stop('source_root_output_limit')
            s.charge(len(s.labels));status=tuple('conditional_derived' if cond>>i&1 else 'fact' if facts>>i&1 else 'unknown' for i in range(len(s.labels)))
            out.append(SourceRootOutcome(q,tuple(vals),status))
        return tuple(out)


def _independent_graph(s,states):
    """Set-only current extensional scenario closure, no producer witnesses."""
    slots={};trans={};accept={};direct={}
    def actual(a,p):
        s.charge();key=a,p
        if key not in slots:
            data={}
            for v,rs in s.e.read(a,p).items():
                m=0
                for r in rs:s.tick(s.word);m|=s.all&~s.bits.get(r.source,0)
                if m:data[v]=m
            slots[key]=data
        return slots[key]
    for x in states:
        s.tick();direct[x]=dict(actual(x.subject,x.predicate));targets=dict(direct[x]);edges={}
        for p in s.e.by[x.predicate]:
            m=s.law_mask[p.key]
            if p.guard:m&=actual(x.subject,p.guard[0]).get(p.guard[1],0)
            s.tick(s.word)
            if not m:continue
            front={x.subject:m}
            for pred in p.prefix:
                nxt={}
                for a,am in front.items():
                    for z,zm in actual(a,pred).items():
                        s.tick(s.word);k=am&zm
                        if k:nxt[z]=nxt.get(z,0)|k
                front=nxt
                if not front:break
            if p.tail is None:
                for z,zm in front.items():s.tick(s.word);targets[z]=targets.get(z,0)|zm
            else:
                for z,zm in front.items():
                    y=ProductState(z,p.tail);s.tick(s.word)
                    if y not in states:raise _Refuse('independent_filtered_transition_outside_base')
                    edges[y]=edges.get(y,0)|zm
        accept[x]=targets;trans[x]=edges
    return accept,trans,direct


def _independent_forward(s,states,accept,trans,direct):
    """Forward root×scenario masks, opposite direction to producer suffix DAG."""
    n=len(s.labels);r=len(s.e.queries);words=max(1,(n*r+63)//64);rep={};allmask=(1<<(n*r))-1
    def repeat(m):
        s.charge(words)
        if m not in rep:
            z=0
            for i in range(r):s.charge(s.word);z|=m<<(i*n)
            rep[m]=z
        return rep[m]
    reached={};front={};out={}
    for i,q in enumerate(s.e.queries):
        x=ProductState(q.subject,q.predicate);m=s.all<<(i*n);s.tick(words);reached[x]=reached.get(x,0)|m;front[x]=front.get(x,0)|m
    while front:
        nxt={}
        for x,bm in front.items():
            s.tick(words)
            for v,m in accept[x].items():
                s.tick(words);k=bm&repeat(m)
                if k:out[v]=out.get(v,0)|k
            for y,m in trans[x].items():
                s.tick(words);k=(bm&repeat(m))&~reached.get(y,0)
                if k:reached[y]=reached.get(y,0)|k;nxt[y]=nxt.get(y,0)|k
        front=nxt
    result=[];total=0;s.charge(len(out)*(1+len(out).bit_length()));ordered=tuple(sorted(out.items()))
    for i,q in enumerate(s.e.queries):
        x=ProductState(q.subject,q.predicate);values=[];facts=cond=0
        for v,m in ordered:
            s.tick(s.word);k=(m>>(i*n))&s.all
            if not k:continue
            ob=k&direct[x].get(v,0);co=k&~ob;facts|=ob;cond|=co;values.append(SourceRootValue(v,ob,co));total+=k.bit_count()
            if total>s.b.max_output:raise _Stop('source_root_output_limit')
        s.charge(n);result.append(SourceRootOutcome(q,tuple(values),tuple('conditional_derived' if cond>>j&1 else 'fact' if facts>>j&1 else 'unknown' for j in range(n))))
    return tuple(result)

def _check_groups(s,result,states,direct):
    groups=result.groups;seen=defaultdict(int);by={p.key:p for p in s.e.productions};s.charge(len(by));allmask=s.all
    if type(groups) is not tuple or len(groups)>s.b.max_groups:raise _Stop('source_group_limit')
    def receipt(a,p,v,r,mask):
        s.tick()
        actual=s.e.read(a,p).get(v,());s.charge(len(actual))
        if type(r) is not Receipt or not all(_text(x) for x in (r.id,r.source,r.version,r.scope_version)) or r not in actual or mask&s.bits.get(r.source,0):raise _Refuse('invalid_current_selected_source_receipt')
    def hop(a,p,h,mask,v=None):
        s.tick()
        if type(h) is not ObservedHop or h.subject!=a or h.predicate!=p or v is not None and h.object!=v or type(h.receipts) is not tuple or len(h.receipts)!=1:raise _Refuse('invalid_selected_source_hop')
        receipt(a,p,h.object,h.receipts[0],mask);return h.object
    for i,g in enumerate(groups):
        s.tick(s.word)
        if type(g) is not SourceWitnessGroup or type(g.state) is not ProductState or g.state not in states or not _text(g.object) or type(g.scenarios) is not int or not 0<g.scenarios<=allmask or type(g.rank) is not int or not 0<=g.rank<=s.b.max_rank or type(g.hops) is not tuple:raise _Refuse('invalid_source_group_shape')
        x,v,m=g.state,g.object,g.scenarios
        if m&seen[x,v]:raise _Refuse('duplicate_source_scenario_witness');
        seen[x,v]|=m
        if g.production is None:
            if g.rank or g.hops or g.guard is not None or g.child is not None:raise _Refuse('observed_source_group_shape')
            receipt(x.subject,x.predicate,v,g.observed,m)
        else:
            p=by.get(g.production)
            if p is None or p.head!=x.predicate or g.observed is not None or m&~s.law_mask[p.key] or len(g.hops)!=len(p.prefix):raise _Refuse('invalid_source_production')
            if p.guard:hop(x.subject,p.guard[0],g.guard,m,p.guard[1])
            elif g.guard is not None:raise _Refuse('unexpected_source_guard')
            a=x.subject
            for role,h in zip(p.prefix,g.hops):a=hop(a,role,h,m)
            if p.tail is None:
                if g.child is not None or a!=v or g.rank!=1:raise _Refuse('invalid_terminal_source_witness')
            else:
                j=g.child
                if type(j) is not int or not 0<=j<i:raise _Refuse('unranked_source_witness')
                ch=groups[j]
                if ch.state!=ProductState(a,p.tail) or ch.object!=v or m&~ch.scenarios or g.rank!=ch.rank+1:raise _Refuse('source_child_scope_or_rank_mismatch')
    # Root output memberships all backed by a selected actual ordered ranked
    # witness; surviving direct root observation requires a direct seed.
    for r in result.outcomes:
        x=ProductState(r.query.subject,r.query.predicate)
        for v in r.values:
            s.tick(s.word)
            if seen[x,v.object]!=(v.observed|v.conditional):raise _Refuse('source_root_witness_membership_mismatch')
    rootset={ProductState(q.subject,q.predicate) for q in result.queries};s.charge(len(rootset))
    expected_direct={}
    for g in groups:
        if g.state in rootset and g.production is None:s.charge(s.word);expected_direct[g.state,g.object]=expected_direct.get((g.state,g.object),0)|g.scenarios
    for r in result.outcomes:
        x=ProductState(r.query.subject,r.query.predicate)
        for v in r.values:
            s.charge(s.word)
            if expected_direct.get((x,v.object),0)!=v.observed:raise _Refuse('direct_source_observation_witness_missing')


def verify_multi_root_source_sensitivity(binding,world,pin,queries,laws,result,*,labels,policy,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),source_budget=SourceSensitivityBudget(),verification_mode='plain'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded source verification required')
    if type(verification_mode) is not str or verification_mode not in ('plain','quotient','quotient_gated'):raise ValueError('explicit source verification mode required')
    m=_Meter(total_work_units);bw=0;e=None;stats=None
    def out(ok,reason):return MultiRootSourceVerification(ok,reason,m.work+bw+(e.engine.work if e is not None else 0),verification_mode,stats if ok else None)
    try:
        m.charge();_input(queries,labels,policy,source_budget)
        if type(result) is not MultiRootSourceResult or type(result.pin) is not CatalogPin or result.pin!=pin or type(result.queries) is not tuple or result.queries!=queries or type(result.labels) is not tuple or result.labels!=labels or type(result.policy) is not str or result.policy!=policy or result.complete is not True or result.hkb_support_qualified is not False or result.source_authority is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.method) is not str or result.method not in ('reverse','scenario_reverse','scenario_forward','root_scalar') or type(result.outcomes) is not tuple or len(result.outcomes)!=len(queries):raise _Refuse('invalid_source_sensitivity_result')
        v=verify_multi_root_regular(binding,world,laws,result.base,pin=pin,queries=queries,budget=replace(budget,max_work_units=min(total_work_units-m.work,budget.max_work_units)),catalog_budget=catalog_budget);bw=v.work
        if not v.ok:return out(False,'strict_unfiltered_current_verification:'+v.reason)
        e=_Multi(binding,world,pin,queries,laws,replace(budget,max_work_units=min(total_work_units-m.work-bw,budget.max_work_units)),catalog_budget);e.preflight_multi();s=_Source(e,labels,policy,source_budget)
        e.charge(len(result.base.link_groups));states=dict.fromkeys(g.link.state for g in result.base.link_groups)
        accept,trans,direct=_independent_graph(s,states)
        if verification_mode in ('quotient','quotient_gated'):
            from .source_scenario_quotient import independent_forward_quotient
            expected,stats=independent_forward_quotient(s,states,accept,trans,direct,gated=verification_mode=='quotient_gated')
        else:expected=_independent_forward(s,states,accept,trans,direct)
        for x in result.outcomes:
            s.charge()
            if type(x) is not SourceRootOutcome or type(x.query) is not Query or type(x.values) is not tuple or len(x.values)>source_budget.max_output or type(x.statuses) is not tuple or len(x.statuses)!=len(labels):raise _Refuse('invalid_root_source_outcome')
            for a in x.values:
                s.charge(s.word)
                if type(a) is not SourceRootValue or not _text(a.object) or type(a.observed) is not int or type(a.conditional) is not int or not 0<=a.observed<=s.all or not 0<=a.conditional<=s.all or a.observed&a.conditional or not a.observed|a.conditional:raise _Refuse('invalid_source_root_membership')
        if result.outcomes!=expected:raise _Refuse('independent_source_root_membership_mismatch')
        _check_groups(s,result,states,direct)
        return out(True,'independent_strict_current_base_source_membership_and_ranked_receipts')
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return out(False,str(ex))


def certified_multi_root_source_sensitivity(binding,world,pin,queries,laws,*,labels,policy,method,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),source_budget=SourceSensitivityBudget(),verification_mode='plain'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded source-sensitivity work required')
    if type(verification_mode) is not str or verification_mode not in ('plain','quotient','quotient_gated'):raise ValueError('explicit source verification mode required')
    if type(method) is not str or method not in ('reverse','scenario_reverse','scenario_forward','root_scalar'):raise ValueError('explicit source sensitivity method required')
    e=_Multi(binding,world,pin,queries,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget);bw=0
    try:
        e.charge();_input(queries,labels,policy,source_budget)
        base=e.run_multi('packed');bw=e.engine.work
        if not base.complete:return MultiRootSourceCertified(base.status,'strict_unfiltered_current_read:'+base.reason,None,bw,bw,0,0,False,verification_mode=verification_mode)
        s=_Source(e,labels,policy,source_budget);accept,trans,reverse=s.producer_graph(e.reached);d=_Dag(s)
        outcomes=d.reverse(accept,reverse,method) if method in ('reverse','scenario_reverse') else d.forward_control(accept,trans,method)
        e.charge(len(d.groups)+len(outcomes));result=MultiRootSourceResult(pin,queries,labels,policy,base,outcomes,tuple(d.groups),method,True)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:
        return MultiRootSourceCertified('hypothesis' if isinstance(ex,_Stop) else 'ineligible' if isinstance(ex,_Ineligible) else 'refused',str(ex),None,e.engine.work,bw,e.engine.work-bw,0,False,verification_mode=verification_mode)
    v=verify_multi_root_source_sensitivity(binding,world,pin,queries,laws,result,labels=labels,policy=policy,total_work_units=total_work_units-e.engine.work,budget=budget,catalog_budget=catalog_budget,source_budget=source_budget,verification_mode=verification_mode)
    return MultiRootSourceCertified('complete_current_source_sensitivity' if v.ok else 'hypothesis',v.reason,result if v.ok else None,e.engine.work+v.work,bw,e.engine.work-bw,v.work,v.ok,verification_mode=verification_mode,quotient_stats=v.quotient_stats)


def selected_source_witness(result,query,target,label,*,total_work_units,source_budget=SourceSensitivityBudget()):
    """Export structural ordered selected current witness; current verifier
    remains required for an externally supplied or later-epoch receipt.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded witness export required')
    m=_Meter(total_work_units)
    try:
        m.charge()
        if type(result) is not MultiRootSourceResult or result.complete is not True or type(result.groups) is not tuple or type(result.queries) is not tuple or type(result.labels) is not tuple or type(query) is not Query or not _text(target) or not _text(label) or len(result.groups)>source_budget.max_groups:raise _Refuse('invalid_source_witness_request')
        m.charge(len(result.queries)+len(result.labels));root=ProductState(query.subject,query.predicate)
        if query not in result.queries or label not in result.labels:raise _Refuse('unrequested_source_root_or_label')
        bit=1<<result.labels.index(label);found=None
        for i,g in enumerate(result.groups):
            m.charge()
            if type(g) is not SourceWitnessGroup or type(g.scenarios) is not int:raise _Refuse('invalid_source_witness_group')
            if g.state==root and g.object==target and g.scenarios&bit:found=i;break
        if found is None:raise _Refuse('unavailable_under_named_source_exclusion')
        steps=[];i=found
        while i is not None:
            m.charge();g=result.groups[i]
            if not g.scenarios&bit or g.object!=target or len(steps)>source_budget.max_rank:raise _Refuse('invalid_source_witness_chain')
            steps.append(g);j=g.child
            if j is not None and (type(j) is not int or not 0<=j<i):raise _Refuse('invalid_source_witness_rank')
            i=j
        return SelectedSourceWitness(query,target,label,tuple(steps),m.work,True,'structural_selected_current_receipt_requires_actual_verification')
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return SelectedSourceWitness(query,target,label,(),m.work,False,str(ex))
