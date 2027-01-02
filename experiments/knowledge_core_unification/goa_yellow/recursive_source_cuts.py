"""Bounded positive recursive least-fixed-point source footprint cuts.

Actual strict unfiltered recursive closure and rank certificate first. Only
set-valued intensional roles, observed-only guards and positive finite HKB
observations are licensed. Source exclusion does not modify HKB or hide an
actual unfiltered conflict. No cyclic self-support: source states are grounded
at observed receipts; every inserted law witness has strictly increasing rank.
The exact target head claim is never a derivation seed (avoids recirculating an observed target through mutual laws); its actual observations remain head candidates. The antichain contains sufficient minimal leaf/fit masks at each typed endpoint.
Independent fresh synchronous closure verifies the final footprint family,
and every cut plus immediate subset is independently requalified under the
exact current source exclusions. All caps are pooled; no partial cuts.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from itertools import combinations
from .proofs import Query,Receipt,MAX_WORK
from .extraction import _edge
from .law_catalog import CatalogBudget
from .recursive_reasoning import RecursiveBudget,certified_recursive_read
from .nested_source_cuts import Cut,CutBudget,_Meter,_Limit,_Refuse,_insert,_berge,_branch,_bits,_words

@dataclass(frozen=True)
class RecursiveSourceBudget:
    max_groups:int=256
    max_slots:int=4096
    max_rows:int=16384
    max_states:int=65536
    max_bucket:int=4096
    max_nodes:int=65536
    max_rank:int=4096
    max_rounds:int=8192
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_groups>1024 or self.max_slots>4096 or self.max_rows>16384 or self.max_states>262144 or self.max_bucket>4096 or self.max_nodes>131072 or self.max_rank>4096 or self.max_rounds>32768:raise ValueError('hard cap')

@dataclass(frozen=True)
class SourceRank:
    subject:str
    predicate:str
    object:str
    rank:int
    kind:str
    leaf:int
    fit:int
    receipt:Receipt|None=None
    law:str|None=None
    children:tuple[int,...]=()
    guard:Receipt|None=None

@dataclass(frozen=True)
class RecursiveSourceCuts:
    status:str
    reason:str
    pin:object
    query:Query
    target:str
    head_group:str|None
    caller_exclusions:tuple[str,...]
    protected_groups:tuple[str,...]
    pairwise:bool
    universe:tuple[str,...]
    footprints:tuple[tuple[str,...],...]
    cuts:tuple[Cut,...]
    max_cut_size:int
    work:int
    base_work:int
    index_work:int
    alternative_work:int
    dual_work:int
    requalification_work:int
    requalifications:int
    rank_nodes_verified:int
    source_states:int
    complete:bool
    method:str
    hkb_support_qualified:bool=False
    source_authority:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    footprint_family_complete:bool=False
    counterexample_footprints:tuple[tuple[str,...],...]=()
    mask_specialization:str='none'
    specialized_checks:int=0

class _Slots:
    """Fresh exact actual current query-demand slots, incl observed-only guards.
    Filtered derivability is a subset of unfiltered demand reachability."""
    def __init__(self,world,pin,base,laws,budget,m):
        self.w,self.pin,self.base,self.b,self.m=world,pin,base,budget,m;self.demands=set(base.demand_keys);self.rows={};self.groups=();self.bits={};self.fit={};self.by=defaultdict(list);self.active={};self.parents=defaultdict(set);self.endpoints=defaultdict(set);self.words=1
        ids=set(base.selected_laws);m.charge(len(ids)+len(laws));admitted=[]
        for law in laws:
            m.charge()
            if law.key in ids:
                admitted.append(law);self.by[law.head].append(law);m.charge(len(law.path)+len(law.sources)+len(law.fit_versions))
                if world.schema[law.head].functional or any(world.scope_versions.get(k)!=v for k,v in law.fit_versions):raise _Refuse('functional_or_stale_law')
        if len(admitted)!=len(ids):raise _Refuse('selected_law_mismatch')
        self.laws=tuple(admitted)
        for n in base.nodes:m.charge();self.endpoints[n.claim.subject,n.claim.predicate].add(n.claim.object)
        # Exact demanded observation slots plus every current selected guard.
        needed=set(self.demands);m.charge(len(needed))
        for a,p in self.demands:
            for law in self.by[p]:
                m.charge()
                if law.guard:needed.add((a,law.guard[0]))
        if len(needed)>budget.max_slots:raise _Limit('source_slot_limit')
        groups=set();count=0
        for a,p in m.sort(needed):
            m.charge(2);role=world.schema[p]
            if world.entities.get(a)!=role.domain:raise _Refuse('slot_type')
            raw=world.lookup(pin.context,a,p)
            if type(raw) is not tuple or len(raw)>budget.max_rows-count:raise _Limit('source_row_limit')
            m.charge(len(raw));count+=len(raw);rs=[];vs=set();last=None
            for row in raw:
                e=_edge(world,row,a,p,pin.context,pin.scope_version,role)
                if last is not None and e.id<=last:raise _Refuse('noncanonical_slot_rows')
                last=e.id;receipt=Receipt(e.id,e.source,e.version,e.scope_version);rs.append((e.object,receipt));groups.add(e.source);vs.add(e.object)
            if role.functional and len(vs)>1:raise _Refuse('unfiltered_actual_functional_conflict')
            self.rows[a,p]=tuple(rs)
        for l in admitted:m.charge(len(l.sources));groups.update(l.sources)
        if len(groups)>budget.max_groups:raise _Limit('source_group_limit')
        self.groups=m.sort(groups);self.words=max(1,(len(self.groups)+63)//64);m.charge(len(self.groups)*self.words);self.bits={g:1<<i for i,g in enumerate(self.groups)}
        for law in admitted:
            mask=0
            for g in law.sources:m.charge(self.words);mask|=self.bits[g]
            self.fit[law.key]=mask
        # Current unfiltered exact proof-table endpoint sets give a static
        # overapproximation of any filtered child-demand dependencies.
        for key in m.sort(self.demands):
            a,p=key;ls=[]
            for law in self.by[p]:
                m.charge(1+len(law.path));world.check(law,a)
                guard=()
                if law.guard:
                    gp,gv=law.guard;rs=self.rows[a,gp];m.charge(len(rs));guard=tuple(r for obj,r in rs if obj==gv)
                    if not guard:continue
                ls.append((law,guard));front={a}
                for pred in law.path:
                    nxt=set()
                    for obj in front:
                        m.charge();child=(obj,pred)
                        if child not in self.demands:raise _Refuse('unfiltered_missing_child_demand')
                        self.parents[child].add(key);values=self.endpoints[child];m.charge(len(values));nxt.update(values)
                    front=nxt
                    if not front:break
            self.active[key]=tuple(ls)
    def mask(self,names):
        out=0
        for g in names:self.m.charge(self.words);out|=self.bits.get(g,0)
        return out
    def decode(self,mask):
        self.m.charge(len(self.groups)*self.words);return tuple(g for i,g in enumerate(self.groups) if mask>>i&1)

class _Producer:
    """Dirty relation-state antichain worklist with actual ranked witnesses."""
    def __init__(self,slots,blocked,pairwise,forbidden):
        self.s,self.m,self.b,self.block,self.pair=slots,slots.m,slots.b,blocked,pairwise
        self.forbidden=forbidden;self.leafblock=blocked;self.table={k:{} for k in slots.demands};self.nodes=[];self.states=0;self.rounds=0;self.dirty=deque();self.inqueue=set()
    def mark(self,key):
        self.m.charge()
        if key not in self.inqueue:self.inqueue.add(key);self.dirty.append(key)
    def insert(self,bucket,l,f,payload):
        remove=[]
        for a,z in bucket:
            self.m.charge(2*self.s.words)
            if a&l==a and z&f==z:return False
            if a&l==l and z&f==f:remove.append((a,z))
        if len(bucket)-len(remove)>=self.b.max_bucket or self.states>=self.b.max_states:raise _Limit('source_antichain_limit')
        self.m.charge(1+len(remove));self.states+=1
        for x in remove:del bucket[x]
        bucket[l,f]=payload();return True
    def node(self,key,obj,l,f,kind,receipt=None,law=None,children=(),guard=None):
        rank=0 if kind=='observed' else 1+max(self.nodes[j].rank for j in children)
        if rank>self.b.max_rank or len(self.nodes)>=self.b.max_nodes:raise _Limit('source_rank_or_node_limit')
        self.m.charge(1+len(children)+int(guard is not None))
        i=len(self.nodes);self.nodes.append(SourceRank(*key,obj,rank,kind,l,f,receipt,law,children,guard));return i
    def add(self,key,obj,kind,l,f,receipt=None,law=None,children=(),guard=None):
        bucket=self.table[key].setdefault((obj,kind),{})
        ok=self.insert(bucket,l,f,lambda:self.node(key,obj,l,f,kind,receipt,law,children,guard))
        if ok:
            for parent in self.s.parents[key]:self.mark(parent)
        return ok
    def join(self,a,b):
        l,f=a;u,v=b;self.m.charge(3*self.s.words)
        if self.pair and l&u:return None
        leaf=l|u;fit=f|v
        return None if leaf&fit else (leaf,fit)
    def scan(self,key):
        a,p=key
        for law,guards in self.s.active[key]:
            self.m.charge(self.s.words);fit=self.s.fit[law.key]
            if fit&self.block:continue
            start={}
            if law.guard is None:self.insert(start,0,fit,lambda:((),None))
            else:
                for r in guards:
                    self.m.charge(self.s.words);bit=self.s.bits[r.source]
                    if not bit&(fit|self.block):self.insert(start,bit,fit,lambda r=r:((),r))
            front={a:start} if start else {}
            for pred in law.path:
                nxt={}
                for obj,prior in front.items():
                    child=self.table[obj,pred]
                    # Freeze child entries for this finite derivation step.
                    self.m.charge(len(child))
                    for (target,_),bucket in tuple(child.items()):
                        for x,(children,guard) in prior.items():
                            for y,node in bucket.items():
                                self.m.charge();state=self.join(x,y)
                                if state is not None:self.insert(nxt.setdefault(target,{}),*state,lambda children=children,node=node,guard=guard:(children+(node,),guard))
                front=nxt
                if not front:break
            for obj,bucket in front.items():
                for (l,f),(children,guard) in bucket.items():self.add(key,obj,'conditional',l,f,law=law.key,children=children,guard=guard)
    def run(self):
        for key in self.m.sort(self.s.demands):
            for obj,r in self.s.rows[key]:
                bit=self.s.bits[r.source];self.m.charge(self.s.words)
                if (*key,obj)!=self.forbidden and not bit&self.leafblock:self.add(key,obj,'observed',bit,0,receipt=r)
            self.mark(key)
        while self.dirty:
            self.m.charge();self.rounds+=1
            if self.rounds>self.b.max_rounds:raise _Limit('source_round_limit')
            key=self.dirty.popleft();self.inqueue.remove(key);self.scan(key)

class _Independent:
    """Separate synchronous set-table closure with no producer state/witness."""
    def __init__(self,s,block,pairwise,forbidden):
        self.s,self.m,self.b,self.block,self.pair=s,s.m,s.b,block,pairwise;self.forbidden=forbidden;self.table={k:{} for k in s.demands};self.states=0
    def admit(self,table,obj,state):
        bucket=table.setdefault(obj,set());l,f=state;drop=[]
        for a,z in bucket:
            self.m.charge(2*self.s.words)
            if a&l==a and z&f==z:return False
            if a&l==l and z&f==f:drop.append((a,z))
        if len(bucket)-len(drop)>=self.b.max_bucket or self.states>=self.b.max_states:raise _Limit('independent_antichain_limit')
        self.m.charge(1+len(drop));self.states+=1
        for x in drop:bucket.remove(x)
        bucket.add(state);return True
    def run(self):
        for key in self.m.sort(self.s.demands):
            for v,r in self.s.rows[key]:
                bit=self.s.bits[r.source];self.m.charge(self.s.words)
                if (*key,v)!=self.forbidden and not bit&self.block:self.admit(self.table[key],(v,False),(bit,0))
        for _ in range(self.b.max_rounds):
            pending={};self.m.charge(len(self.table))
            for key,table in self.table.items():
                a,p=key
                # Independently enumerate laws and current observed guards,
                # not the producer's active/dependency scheduling table.
                for law in self.s.by[p]:
                    self.m.charge(1+self.s.words);fit=self.s.fit[law.key]
                    if fit&self.block:continue
                    start={}
                    if law.guard is None:self.admit(start,a,(0,fit))
                    else:
                        for v,r in self.s.rows[a,law.guard[0]]:
                            self.m.charge(self.s.words);bit=self.s.bits[r.source]
                            if v==law.guard[1] and not bit&(fit|self.block):self.admit(start,a,(bit,fit))
                    front=start
                    for pred in law.path:
                        nxt={}
                        for entity,prior in front.items():
                            for (obj,_),child in self.table[entity,pred].items():
                                for l,f in prior:
                                    for u,v in child:
                                        self.m.charge(1+3*self.s.words)
                                        if (self.pair and l&u) or (l|u)&(f|v):continue
                                        self.admit(nxt,obj,(l|u,f|v))
                        front=nxt
                        if not front:break
                    for obj,states in front.items():
                        for state in states:self.admit(pending.setdefault(key,{}),(obj,True),state)
            changed=False
            for key,table in pending.items():
                for item,states in table.items():
                    for state in states:changed|=self.admit(self.table[key],item,state)
            if not changed:return
        raise _Limit('independent_fixpoint_round_limit')

class _BooleanProducer(_Producer):
    # Uniform fit set + no pairwise constraint: after actual leaves are
    # filtered against one current head group, caller mask, and common fit,
    # every proof of a typed endpoint/kind is interchangeable.
    def __init__(self,s,block,forbidden,common_fit):
        super().__init__(s,block,False,forbidden);self.leafblock=block|common_fit
    def insert(self,bucket,l,f,payload):
        self.m.charge()
        if bucket:return False
        return super().insert(bucket,l,f,payload)

class _BooleanIndependent:
    def __init__(self,s,blocked_leaf,forbidden):
        self.s,self.m,self.b=s,s.m,s.b;self.blocked_leaf=blocked_leaf;self.forbidden=forbidden;self.table={k:set() for k in s.demands};self.states=0
    def add(self,bucket,state):
        self.m.charge()
        if state in bucket:return False
        if self.states>=self.b.max_states:raise _Limit('fixed_source_state_limit')
        self.states+=1;bucket.add(state);return True
    def run(self):
        for key in self.m.sort(self.s.demands):
            for v,r in self.s.rows[key]:
                self.m.charge(self.s.words)
                if (*key,v)!=self.forbidden and not self.s.bits[r.source]&self.blocked_leaf:self.add(self.table[key],(v,False))
        for _ in range(self.b.max_rounds):
            pending=defaultdict(set);self.m.charge(len(self.table))
            for key in self.table:
                a,p=key
                for law in self.s.by[p]:
                    self.m.charge()
                    if law.guard:
                        gp,gv=law.guard;rs=self.s.rows[a,gp];self.m.charge(len(rs)*self.s.words)
                        if not any(v==gv and not self.s.bits[r.source]&self.blocked_leaf for v,r in rs):continue
                    frontier={a}
                    for pred in law.path:
                        nxt=set()
                        for obj in frontier:
                            rel=self.table[obj,pred];self.m.charge(len(rel))
                            nxt.update(v for v,_ in rel)
                        frontier=nxt
                        if not frontier:break
                    for obj in frontier:self.add(pending[key],(obj,True))
            changed=False
            for key,rs in pending.items():
                for state in rs:changed|=self.add(self.table[key],state)
            if not changed:return
        raise _Limit('fixed_source_round_limit')

def _verify_nodes(p,independent_slots=None):
    """Independent grounded rank/path/mask replay of all produced witnesses."""
    s=independent_slots or p.s;m=s.m;lawby={l.key:l for l in s.laws};m.charge(len(lawby))
    for i,n in enumerate(p.nodes):
        m.charge(2+s.words);key=n.subject,n.predicate
        if key not in s.demands or n.rank>p.b.max_rank:raise _Refuse('ranked_source_shape')
        if n.kind=='observed':
            rows=s.rows[key];m.charge(len(rows))
            if (*key,n.object)==p.forbidden or n.rank!=0 or n.law is not None or n.children or n.guard is not None or (n.object,n.receipt) not in rows or n.fit or n.leaf!=s.bits[n.receipt.source]:raise _Refuse('actual_source_receipt_mismatch')
        else:
            law=lawby.get(n.law)
            if n.kind!='conditional' or law is None or law.head!=n.predicate or len(n.children)!=len(law.path) or n.receipt is not None:raise _Refuse('ranked_source_law_shape')
            s.w.check(law,n.subject);a=n.subject;leaf=0;fit=s.fit[law.key];ranks=[]
            if law.guard:
                rs=s.rows[a,law.guard[0]];m.charge(len(rs))
                if (law.guard[1],n.guard) not in rs:raise _Refuse('ranked_source_guard')
                leaf|=s.bits[n.guard.source]
            elif n.guard is not None:raise _Refuse('extra_source_guard')
            for pred,j in zip(law.path,n.children):
                m.charge(1+3*s.words)
                if type(j) is not int or not 0<=j<i:raise _Refuse('cyclic_source_witness')
                child=p.nodes[j]
                if (child.subject,child.predicate)!=(a,pred) or (p.pair and leaf&child.leaf):raise _Refuse('ordered_source_child')
                leaf|=child.leaf;fit|=child.fit;ranks.append(child.rank);a=child.object
            if a!=n.object or n.rank!=1+max(ranks) or (leaf,fit)!=(n.leaf,n.fit):raise _Refuse('source_rank_or_mask_mismatch')
        if n.leaf&n.fit or (n.leaf|n.fit)&p.block:raise _Refuse('source_exclusion_or_fit_mismatch')
    return len(p.nodes)

def _eligible(s,table,root,target,head_group,block,*,producer,universe,bound):
    """All inclusion-minimal projected eligible conditional footprints."""
    heads={r.source for obj,r in s.rows[root] if obj==target and (head_group is None or r.source==head_group)};s.m.charge(len(s.rows[root]))
    states=table[root].get((target,'conditional' if producer else True),())
    out=set();idx={g:1<<i for i,g in enumerate(universe)}
    for g in heads:
        s.m.charge(s.words);bit=s.bits[g]
        if bit&block:continue
        for leaf,fit in states:
            s.m.charge(s.words)
            if (leaf|fit)&bit:continue
            names=s.decode(leaf|fit|bit);mask=0
            for name in names:s.m.charge();mask|=idx.get(name,0)
            _insert(out,mask,s.m,bound)
    return out

def _one_witness(p,root,target,head_group,block):
    s=p.s
    for obj,r in s.rows[root]:
        s.m.charge()
        if obj!=target or (head_group is not None and r.source!=head_group):continue
        bit=s.bits[r.source];s.m.charge(s.words)
        if bit&block:continue
        for leaf,fit in p.table[root].get((target,'conditional'),{}):
            s.m.charge(s.words)
            if not (leaf|fit)&bit:return s.decode(leaf|fit|bit)
    return ()

def recursive_source_cuts(binding,world,pin,query,laws,*,target,total_work_units,
        recursive_budget=RecursiveBudget(),source_budget=RecursiveSourceBudget(),cut_budget=CutBudget(),
        catalog_budget=CatalogBudget(),caller_exclusions=(),protected_groups=(),head_group=None,pairwise=False,method='symbolic',linear_mode='none'):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or method not in ('symbolic','exhaustive','implicit') or linear_mode not in ('none','auto'):raise ValueError('invalid cap/method')
    m=_Meter(total_work_units);bw=iw=aw=dw=rw=nr=rn=ss=spec_checks=0;spec='none';universe=fp=out=ce=()
    def finish(status,reason,ok=False):
        return RecursiveSourceCuts(status,reason,pin,query,target,head_group,caller_exclusions,protected_groups,pairwise,universe,fp if ok else (),out if ok else (),cut_budget.max_cut_size,m.work,bw,iw,aw,dw,rw,nr,rn,ss,ok,method,footprint_family_complete=ok and method=='symbolic',counterexample_footprints=ce if ok else (),mask_specialization=spec,specialized_checks=spec_checks)
    try:
        if type(query) is not Query or query.object is not None or type(target) is not str or not target or type(pairwise) is not bool or (head_group is not None and type(head_group) is not str):return finish('refused','invalid_query')
        for names in (caller_exclusions,protected_groups):
            if type(names) is not tuple or len(names)>source_budget.max_groups or any(type(g) is not str or not g or len(g)>1024 for g in names) or len(set(names))!=len(names):return finish('refused','invalid_source_groups')
            m.charge(len(names))
        base=certified_recursive_read(binding,world,pin,query,laws,total_work_units=total_work_units-m.work,budget=recursive_budget,catalog_budget=catalog_budget,method='delta',completeness_mode='closure')
        bw=base.work;m.charge(bw)
        if not base.complete:return finish('unqualified','unfiltered_recursive:'+base.reason)
        local=base.result
        if not local.recursive_roles:return finish('ineligible','use_acyclic_source_cut_operator')
        if target not in {v for v,_ in local.values}:return finish('unknown_target','not_currently_grounded')
        root=(query.subject,query.predicate);start=m.work
        # Two separately reconstructed exact actual demand-slot indices;
        # immutable within this invocation, never retained across calls.
        s=_Slots(world,pin,local,laws,source_budget,m);i=_Slots(world,pin,local,laws,source_budget,m);iw=m.work-start
        if s.groups!=i.groups:raise _Refuse('current_source_group_index_mismatch')
        heads={r.source for obj,r in s.rows[root] if obj==target};m.charge(len(s.rows[root]))
        if not heads:return finish('unobserved_conditional_head','no_current_observed_head_group')
        if head_group is not None and head_group not in heads:return finish('unknown_head_group','head_group_not_currently_observed')
        universe=tuple(g for g in s.groups if g not in set(caller_exclusions)|set(protected_groups));m.charge(len(s.groups))
        if len(universe)>cut_budget.max_groups:raise _Limit('cut_group_limit')
        blocked=s.mask(caller_exclusions)
        def decode(mask):
            m.charge(len(universe));return tuple(g for j,g in enumerate(universe) if mask>>j&1)
        checked={}
        common_fit=s.fit[s.laws[0].key] if s.laws else 0
        uniform=not pairwise and all(s.fit[l.key]==common_fit for l in s.laws);m.charge(len(s.laws))
        grammar=None
        if uniform and linear_mode=='auto':
            from .regular_source_mask import admit,qualify_head
            grammar=admit(s,root,pairwise=pairwise)
            if grammar is not None:spec=grammar.orientation+'_regular_fixed_fit'
        def evaluate(mask,need_family=False):
            nonlocal nr,rw,rn,ss,spec_checks
            m.charge()
            if mask in checked and (not need_family or checked[mask][0] is not None):return checked[mask]
            if nr>=cut_budget.max_requalifications:raise _Limit('recursive_cut_requalification_limit')
            start=m.work;nr+=1;block=blocked|s.mask(decode(mask))
            if uniform and not need_family:
                # Strong exact fixed-fit existential control: one head group
                # at a time, actual filtered positive LFP + independent scan.
                # Positive can stop at an independently ranked witness;
                # a negative checks every actual eligible head group.
                witness=()
                for g in m.sort(heads):
                    m.charge(s.words)
                    if head_group is not None and g!=head_group:continue
                    bit=s.bits[g];bg=block|bit
                    if bit&block or common_fit&bg:continue
                    if grammar is not None:
                        spec_checks+=1;witness,nodes,states=qualify_head(s,i,grammar,root,target,bg,common_fit,bit);rn+=nodes;ss+=states
                        if witness:break
                    else:
                        prod=_BooleanProducer(s,bg,(*root,target),common_fit);prod.run();rn+=_verify_nodes(prod,i)
                        ind=_BooleanIndependent(i,bg|common_fit,(*root,target));ind.run();ss+=prod.states+ind.states
                        bucket=prod.table[root].get((target,'conditional'),{})
                        if bool(bucket)!=((target,True) in ind.table[root]):raise _Refuse('fixed_recursive_source_mismatch')
                        if bucket:
                            l,f=next(iter(bucket));witness=s.decode(l|f|bit);break
                checked[mask]=(None,witness)
            else:
                prod=_Producer(s,block,pairwise,(*root,target));prod.run();rn+=_verify_nodes(prod,i);ind=_Independent(i,block,pairwise,(*root,target));ind.run();ss+=prod.states+ind.states
                a=_eligible(s,prod.table,root,target,head_group,block,producer=True,universe=universe,bound=cut_budget.max_footprints)
                b=_eligible(i,ind.table,root,target,head_group,block,producer=False,universe=universe,bound=cut_budget.max_footprints)
                if a!=b:raise _Refuse('current_recursive_source_footprint_mismatch')
                witness=_one_witness(prod,root,target,head_group,block)
                if bool(a)!=bool(witness):raise _Refuse('recursive_source_witness_mismatch')
                checked[mask]=(a,witness)
            rw+=m.work-start
            return checked[mask]
        # Symbolic needs complete eligible footprints; exhaustive fixed-fit
        # control checks Boolean existence only, not a gratuitous full family.
        start=m.work;a,witness=evaluate(0,need_family=method=='symbolic');aw=m.work-start;rw=0
        if not witness:return finish('no_eligible_conditional','observed_head_has_no_eligible_conditional',True)
        if method=='symbolic':
            fp=tuple(decode(x) for x in m.sort(a,key=lambda x:(x.bit_count(),x)))
            if 0 in a:
                if not evaluate((1<<len(universe))-1)[1]:raise _Refuse('protected_footprint_mismatch')
                return finish('no_cut_protected','eligible_proof_uses_only_protected_groups',True)
            start=m.work;cuts,_=_berge(a,cut_budget,m);other,_=_branch(a,cut_budget,m);dw=m.work-start
            if cuts!=other:raise _Refuse('independent_dual_mismatch')
        elif method=='implicit':
            # Counterexample-guided transversal generation. H is only a
            # subset (antichain projection) of actual independently qualified
            # footprints, not a claim of complete alternative enumeration.
            # When every minimal H-transversal up to k is an actual cut,
            # every true minimal cut up to k equals one of those transversals.
            idx={g:1<<j for j,g in enumerate(universe)};family=set()
            def projection(foot):
                z=0
                for g in foot:m.charge();z|=idx.get(g,0)
                return z
            z=projection(witness);_insert(family,z,m,cut_budget.max_footprints);states=0
            while True:
                if 0 in family:
                    ce=tuple(decode(x) for x in m.sort(family))
                    if not evaluate((1<<len(universe))-1)[1]:raise _Refuse('protected_counterexample_mismatch')
                    return finish('no_cut_protected','eligible_proof_uses_only_protected_groups',True)
                start=m.work;cuts,s1=_berge(family,cut_budget,m);other,s2=_branch(family,cut_budget,m);dw+=m.work-start;states+=s1+s2+1
                if states>cut_budget.max_states:raise _Limit('implicit_dual_state_limit')
                if cuts!=other:raise _Refuse('independent_implicit_dual_mismatch')
                counterexample=None
                for c in m.sort(cuts,key=lambda x:(x.bit_count(),x)):
                    foot=evaluate(c)[1]
                    if foot:
                        z=projection(foot);m.charge(_words(z,c))
                        if z&c:raise _Refuse('counterexample_not_currently_surviving')
                        counterexample=z;break
                if counterexample is None:
                    ce=tuple(decode(x) for x in m.sort(family,key=lambda z:(z.bit_count(),z)));break
                before=frozenset(family);m.charge(len(before));_insert(family,counterexample,m,cut_budget.max_footprints)
                if family==before:raise _Refuse('counterexample_did_not_refine_constraints')
        else:
            if protected_groups and evaluate((1<<len(universe))-1)[1]:return finish('no_cut_protected','eligible_proof_uses_only_protected_groups',True)
            cuts=set();states=0
            for size in range(1,min(cut_budget.max_cut_size,len(universe))+1):
                for combo in combinations(range(len(universe)),size):
                    states+=1;m.charge(1+len(combo))
                    if states>cut_budget.max_states:raise _Limit('exhaustive_cut_state_limit')
                    x=sum(1<<j for j in combo);skip=False
                    for c in cuts:
                        m.charge(_words(x,c))
                        if c&x==c:skip=True;break
                    if not skip and not evaluate(x)[1]:
                        if len(cuts)>=cut_budget.max_cuts:raise _Limit('cut_limit')
                        cuts.add(x)
        outputs=[]
        for c in m.sort(cuts,key=lambda x:(x.bit_count(),x)):
            if evaluate(c)[1]:raise _Refuse('recursive_cut_not_complete')
            minimal=[]
            for bit in _bits(c,m):
                witness=evaluate(c^bit)[1]
                if not witness:raise _Refuse('recursive_cut_not_minimal')
                minimal.append((universe[bit.bit_length()-1],witness))
            outputs.append(Cut(decode(c),tuple(minimal)))
        out=tuple(outputs);m.charge(1+len(out))
        if world.version!=pin.generation or world.scope_versions.get(pin.context)!=pin.scope_version:raise _Refuse('snapshot_changed')
        return finish('minimal_cuts' if out else 'no_cut_within_bound','complete_current_recursive_source_cut_diagnostics',True)
    except _Limit as e:return finish('incomplete',str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as e:return finish('refused',str(e))

@dataclass(frozen=True)
class RecursiveCutVerification:
    ok:bool
    reason:str
    work:int

def verify_recursive_source_cuts(binding,world,pin,query,laws,expected,*,total_work_units,
        recursive_budget=RecursiveBudget(),source_budget=RecursiveSourceBudget(),cut_budget=CutBudget(),catalog_budget=CatalogBudget()):
    """Strict current replay of a diagnostic receipt; no prior result authority."""
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:return RecursiveCutVerification(False,'invalid_cap',0)
    if type(expected) is not RecursiveSourceCuts or not expected.complete or expected.pin!=pin or expected.query!=query or expected.method not in ('symbolic','exhaustive','implicit') or expected.max_cut_size!=cut_budget.max_cut_size or expected.execution_permitted or expected.write_permitted or expected.source_authority or expected.hkb_support_qualified:return RecursiveCutVerification(False,'invalid_or_stale_receipt',0)
    m=_Meter(total_work_units)
    try:
        if type(expected.universe) is not tuple or len(expected.universe)>cut_budget.max_groups:raise _Refuse('invalid_universe')
        m.charge(1+len(expected.universe))
        for family in (expected.footprints,expected.counterexample_footprints):
            if type(family) is not tuple or len(family)>cut_budget.max_footprints:raise _Refuse('invalid_footprint_family')
            for edge in family:
                if type(edge) is not tuple or len(edge)>cut_budget.max_groups:raise _Refuse('invalid_footprint')
                m.charge(1+len(edge))
        if type(expected.cuts) is not tuple or len(expected.cuts)>cut_budget.max_cuts:raise _Refuse('invalid_cut_set')
        for c in expected.cuts:
            if type(c) is not Cut or type(c.groups) is not tuple or type(c.minimality) is not tuple or len(c.groups)>cut_budget.max_cut_size or len(c.minimality)>cut_budget.max_cut_size:raise _Refuse('invalid_cut_shape')
            m.charge(1+len(c.groups))
            for item in c.minimality:
                if type(item) is not tuple or len(item)!=2 or type(item[1]) is not tuple or len(item[1])>source_budget.max_groups:raise _Refuse('invalid_minimality_shape')
                m.charge(1+len(item[1]))
        r=recursive_source_cuts(binding,world,pin,query,laws,target=expected.target,total_work_units=total_work_units-m.work,recursive_budget=recursive_budget,source_budget=source_budget,cut_budget=cut_budget,catalog_budget=catalog_budget,caller_exclusions=expected.caller_exclusions,protected_groups=expected.protected_groups,head_group=expected.head_group,pairwise=expected.pairwise,method=expected.method,linear_mode='auto' if expected.mask_specialization!='none' else 'none')
        m.charge(r.work)
        ok=r.complete and (r.status,r.universe,r.footprints,r.counterexample_footprints,r.footprint_family_complete,r.cuts,r.mask_specialization)==(expected.status,expected.universe,expected.footprints,expected.counterexample_footprints,expected.footprint_family_complete,expected.cuts,expected.mask_specialization)
        return RecursiveCutVerification(ok,'current_complete_recursive_cut_replay' if ok else 'current_replay_mismatch:'+r.reason,m.work)
    except (_Limit,_Refuse,ValueError,TypeError,KeyError,AttributeError):return RecursiveCutVerification(False,'invalid_or_bounded_receipt',m.work)
