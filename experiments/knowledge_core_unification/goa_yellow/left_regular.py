"""Bounded typed left-linear regular grammar, fixed-root product closure.

Every relevant declaration has either an extensional-only terminal body, or
one intensional role first followed by an extensional suffix. All nonterminal
subjects remain the original root. No global reverse HKB index is required.
Read-only conditional GOA; no HKB support assertion, native or write permission.
"""
from collections import defaultdict,deque,Counter
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .regular_recursive import _Regular,_Ineligible,ObservedHop,RegularWitnessStep
from .slot_signatures import SlotSignature,capture_slots as _capture_slots

@dataclass(frozen=True,order=True)
class LeftState:
    predicate:str
    object:str

@dataclass(frozen=True)
class LeftProduction:
    key:str
    head:str
    lead:str|None
    suffix:tuple[str,...]
    guard:tuple[str,str]|None

@dataclass(frozen=True)
class LeftLink:
    state:LeftState
    parent:LeftState|None
    rank:int
    production:str|None=None
    hops:tuple[ObservedHop,...]=()
    guard:ObservedHop|None=None
    observed_receipts:tuple[Receipt,...]=()

@dataclass(frozen=True)
class LeftValue:
    object:str
    status:str
    rank:int

@dataclass(frozen=True)
class LeftResult:
    status:str
    reason:str
    query:Query
    pin:object
    productions:tuple[LeftProduction,...]
    active_roles:tuple[str,...]
    tree:tuple[LeftLink,...]
    values:tuple[LeftValue,...]
    missing_guards:tuple[tuple[str,str],...]
    work:int
    rows:int
    slots:int
    states:int
    shared_suffix:bool
    global_suffix:bool
    prefix_hits:int
    continuation_hits:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class LeftVerification:
    ok:bool
    reason:str
    work:int
    prefix_hits:int=0
    slot_signatures:tuple[SlotSignature,...]|None=None
    capture_work:int=0

@dataclass(frozen=True)
class LeftCertified:
    status:str
    reason:str
    result:LeftResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _Left(_Regular):
    # Reuse frozen actual-slot read primitive, budget meter, path frontier only;
    # grammar, demand extraction, product propagation and certificate differ.
    def __init__(self,binding,world,pin,query,laws,budget,catalog_budget,shared_suffix=False,global_suffix=False):
        super().__init__(binding,world,pin,query,laws,budget,catalog_budget)
        self.active_roles=[];self.active={};self.reverse=defaultdict(list);self.guards={};self.shared_suffix=shared_suffix;self.global_suffix=global_suffix;self.prefix_hits=0;self.continuation_hits=0
    def preflight(self):
        self.engine.preflight();by=self.engine.byhead;heads={h for h,ls in by.items() if ls};self.charge(len(by));prods=[]
        if self.q.predicate not in heads:raise _Ineligible('no_intensional_query')
        root_kind=self.world.entities[self.q.subject]
        for h,ls in by.items():
            for l in ls:
                self.charge(1+len(l.path));positions=[i for i,p in enumerate(l.path) if p in heads]
                if positions and positions!=[0]:raise _Ineligible('non_left_linear_body')
                lead=l.path[0] if positions else None;suffix=l.path[1:] if positions else l.path
                if self.world.schema[h].domain!=root_kind or (lead and self.world.schema[lead].domain!=root_kind):raise _Ineligible('root_domain_mismatch')
                if any(self.world.schema[p].functional for p in (h,*l.path)):raise _Ineligible('functional_path_role')
                prods.append(LeftProduction(l.key,h,lead,suffix,l.guard));self.actual_laws[l.key]=l
        self.charge(len(prods)*(1+len(prods).bit_length()));self.productions=tuple(sorted(prods,key=lambda p:p.key))
        for p in self.productions:self.by.setdefault(p.head,[]).append(p)
    def root_guard(self,p):
        self.state(1+len(p.suffix)+int(p.lead is not None)+int(p.guard is not None));a=self.q.subject;self.world.check(self.actual_laws[p.key],a)
        if p.guard is None:return True,None
        gp,gv=p.guard;vs=self.read(a,gp)
        if not vs:self.missing.add((a,gp))
        if gv not in vs:return False,None
        return True,ObservedHop(a,gp,gv,vs[gv])
    def demand_roles(self):
        todo=deque([self.q.predicate]);seen={self.q.predicate}
        while todo:
            h=todo.popleft();self.state();self.active_roles.append(h);active=[]
            for p in self.by[h]:
                ok,g=self.root_guard(p)
                if not ok:continue
                active.append(p);self.guards[p.key]=g
                if p.lead is not None:
                    self.reverse[p.lead].append(p)
                    if p.lead not in seen:seen.add(p.lead);todo.append(p.lead)
            self.active[h]=tuple(active)
    def reusable(self,rules):
        if not self.shared_suffix or len(rules)<2:return set()
        counts=Counter()
        for p in rules:
            self.charge(len(p.suffix))
            for i in range(1,len(p.suffix)+1):counts[p.suffix[:i]]+=1
        self.charge(len(counts));return {p for p,n in counts.items() if n>1}
    def shared_paths(self,start,suffix,reusable,cache):
        if not reusable:return self.paths(start,suffix)
        front={start:()};offset=0
        for i in range(len(suffix),0,-1):
            self.charge()
            if suffix[:i] in cache:front=cache[suffix[:i]];offset=i;self.prefix_hits+=1;break
        for i in range(offset,len(suffix)):
            pred=suffix[i];nxt={}
            for u,path in front.items():
                for v,rs in self.read(u,pred).items():
                    self.state()
                    if v not in nxt:
                        if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                        self.charge(len(path)+1);nxt[v]=path+(ObservedHop(u,pred,v,rs),)
            front=nxt;key=suffix[:i+1]
            if key in reusable:
                self.charge(len(cache)+1);retained=sum(len(x) for x in cache.values())
                if retained+len(front)<=min(4096,self.b.max_values):self.charge(len(front));cache[key]=front
            if not front:break
        return front
    def add_link(self,l):
        self.state(1+len(l.hops)+sum(len(h.receipts) for h in l.hops)+len(l.observed_receipts)+(len(l.guard.receipts)+1 if l.guard else 0))
        if len(self.tree)>=self.b.max_values or l.rank>self.b.max_rank:raise _Stop('product_or_rank_limit')
        self.tree[l.state]=l
    def evaluate(self):
        self.demand_roles();todo=deque();a=self.q.subject
        # All actual observations are admitted before any conditional seed or
        # transition, so a direct observed claim never becomes derived status.
        for h in self.active_roles:
            for v,rs in self.read(a,h).items():
                self.state();x=LeftState(h,v);self.add_link(LeftLink(x,None,0,observed_receipts=rs));todo.append(x)
        terminal=tuple(p for h in self.active_roles for p in self.active[h] if p.lead is None);reuse=self.reusable(terminal);cache={}
        for p in terminal:
            for v,hops in self.shared_paths(a,p.suffix,reuse,cache).items():
                self.state();x=LeftState(p.head,v)
                if x not in self.tree:self.add_link(LeftLink(x,None,1,p.key,hops,self.guards[p.key]));todo.append(x)
        if self.global_suffix:self.global_propagation(todo)
        else:
            reuse_by={h:self.reusable(ls) for h,ls in self.reverse.items()} if self.shared_suffix else {}
            while todo:
                x=todo.popleft();self.state();rank=self.tree[x].rank;cache={}
                for p in self.reverse[x.predicate]:
                    for v,hops in self.shared_paths(x.object,p.suffix,reuse_by.get(x.predicate,()),cache).items():
                        self.state();dest=LeftState(p.head,v)
                        if dest not in self.tree:self.add_link(LeftLink(dest,x,rank+1,p.key,hops,self.guards[p.key]));todo.append(dest)
        for x,l in self.tree.items():
            self.state()
            if x.predicate==self.q.predicate:
                if len(self.tree)+len(self.out)>=self.b.max_values:raise _Stop('output_limit')
                self.out[x.object]=LeftValue(x.object,'observed' if l.rank==0 else 'conditional_law',l.rank)
    def global_propagation(self,todo):
        # For a fixed root, an intermediate suffix continuation depends only
        # on production, position and endpoint. Merge there, not at the
        # already-deduplicated lead/product endpoints. Suffix depth <= 3.
        seen=set()
        while todo:
            parent=todo.popleft();self.state();rank=self.tree[parent].rank
            for p in self.reverse[parent.predicate]:
                def visit(pos,current,hops):
                    self.state()
                    if pos==len(p.suffix):
                        dest=LeftState(p.head,current)
                        if dest not in self.tree:
                            self.add_link(LeftLink(dest,parent,rank+1,p.key,hops,self.guards[p.key]));todo.append(dest)
                        return
                    if pos:
                        key=(p.key,pos,current)
                        if key in seen:self.continuation_hits+=1;return
                        seen.add(key)
                    pred=p.suffix[pos]
                    for v,rs in self.read(current,pred).items():
                        self.state();self.charge(len(hops)+1);visit(pos+1,v,hops+(ObservedHop(current,pred,v,rs),))
                visit(0,parent.object,())
    def run(self):
        complete=False;tree=();values=();active=()
        try:
            self.preflight();self.evaluate();self.charge(len(self.out)*(1+len(self.out).bit_length())+len(self.tree)+len(self.active_roles)*(1+len(self.active_roles).bit_length())+len(self.missing)*(1+len(self.missing).bit_length()))
            tree=tuple(self.tree.values());values=tuple(self.out[v] for v in sorted(self.out));active=tuple(sorted(self.active_roles));complete=True
            status='unknown' if not values else 'fact' if all(v.status=='observed' for v in values) else 'conditional_derived';reason='exact_typed_left_linear_product_closure'
        except _Ineligible as e:status='ineligible';reason=str(e)
        except _Stop as e:status='hypothesis';reason=str(e)
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';reason=str(e)
        return LeftResult(status,reason,self.q,self.pin,self.productions,active,tree,values,tuple(sorted(self.missing)),self.engine.work,self.rows,len(self.slots),self.states,self.shared_suffix,self.global_suffix,self.prefix_hits,self.continuation_hits,complete)

def left_regular(binding,world,pin,query:Query,laws:tuple,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),shared_suffix=False,global_suffix=False):
    if type(shared_suffix) is not bool or type(global_suffix) is not bool or (shared_suffix and global_suffix):raise ValueError('invalid sharing mode')
    return _Left(binding,world,pin,query,laws,budget,catalog_budget,shared_suffix,global_suffix).run()

def verify_left_regular(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),capture_slots=False):
    """Independent active grammar demand, rooted rank and final closure."""
    if type(capture_slots) is not bool:raise ValueError('invalid slot capture flag')
    e=_Left(binding,world,pin,query,laws,budget,catalog_budget,shared_suffix=getattr(result,'shared_suffix',False),global_suffix=getattr(result,'global_suffix',False))
    try:
        if type(result) is not LeftResult or result.pin!=pin or result.query!=query or type(result.shared_suffix) is not bool or type(result.global_suffix) is not bool or (result.shared_suffix and result.global_suffix) or not result.complete or result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived','unknown'):raise _Refuse('invalid_result')
        if len(result.tree)+len(result.values)>budget.max_values:raise _Stop('value_limit')
        e.preflight()
        if result.productions!=e.productions:raise _Refuse('production_mismatch')
        a=query.subject;root=query.predicate;active={};guards={};reverse=defaultdict(list);todo=[root];roles={root}
        # Independent role-demand fixed point: all active leftmost dependency
        # roles are required even if their eventual fact set is empty.
        while todo:
            h=todo.pop();e.state();ls=[]
            for p in e.by[h]:
                ok,g=e.root_guard(p)
                if not ok:continue
                active[p.key]=p;guards[p.key]=g;ls.append(p)
                if p.lead is not None:
                    reverse[p.lead].append(p)
                    if p.lead not in roles:roles.add(p.lead);todo.append(p.lead)
        e.charge(len(roles)*(1+len(roles).bit_length()))
        if tuple(sorted(roles))!=result.active_roles:raise _Refuse('active_roles_mismatch')
        links={}
        def path_witness(start,p,hops):
            if type(hops) is not tuple or len(hops)!=len(p.suffix):raise _Refuse('suffix_length')
            current=start
            for role,h in zip(p.suffix,hops):
                if type(h) is not ObservedHop:raise _Refuse('hop_type')
                e.state(1+len(h.receipts))
                if h.subject!=current or h.predicate!=role or not h.receipts or e.read(current,role).get(h.object)!=h.receipts:raise _Refuse('hop_receipt_mismatch')
                current=h.object
            return current
        for l in result.tree:
            if type(l) is not LeftLink or type(l.state) is not LeftState:raise _Refuse('link_type')
            e.state(1+len(l.observed_receipts));x=l.state
            if x in links or x.predicate not in roles or type(l.rank) is not int or not 0<=l.rank<=budget.max_rank:raise _Refuse('invalid_product_rank')
            if l.production is None:
                if l.parent is not None or l.rank or l.hops or l.guard is not None or not l.observed_receipts or e.read(a,x.predicate).get(x.object)!=l.observed_receipts:raise _Refuse('observed_seed_mismatch')
            else:
                p=active.get(l.production)
                if p is None or p.head!=x.predicate or l.observed_receipts or l.guard!=guards[p.key]:raise _Refuse('production_or_guard_mismatch')
                if p.lead is None:
                    if l.parent is not None or l.rank!=1:raise _Refuse('terminal_rank')
                    start=a
                else:
                    parent=links.get(l.parent)
                    if parent is None or l.parent.predicate!=p.lead or l.rank!=parent.rank+1:raise _Refuse('product_parent_rank')
                    start=l.parent.object
                if path_witness(start,p,l.hops)!=x.object:raise _Refuse('suffix_endpoint_mismatch')
            links[x]=l
        def endpoints(start,suffix,reusable=(),cache=None,initial=None):
            front={start} if initial is None else initial;offset=0
            if reusable:
                for i in range(len(suffix),0,-1):
                    e.charge()
                    if suffix[:i] in cache:front=cache[suffix[:i]];offset=i;e.prefix_hits+=1;break
            for i in range(offset,len(suffix)):
                pred=suffix[i];nxt=set();e.charge(len(front)*(1+len(front).bit_length()))
                for u in sorted(front):
                    vs=e.read(u,pred);e.state(len(vs))
                    for v in vs:
                        if v not in nxt and len(nxt)>=budget.max_values:raise _Stop('frontier_limit')
                        nxt.add(v)
                front=nxt;key=suffix[:i+1]
                if key in reusable:
                    e.charge(len(cache)+1);retained=sum(len(x) for x in cache.values())
                    if retained+len(front)<=min(4096,budget.max_values):e.charge(len(front));cache[key]=front
                if not front:break
            return front
        # All observed values and enabled extensional terminal alternatives are
        # mandatory roots in the positive least model (or already witnessed).
        for h in sorted(roles):
            e.state()
            for v,rs in e.read(a,h).items():
                e.state();l=links.get(LeftState(h,v))
                if l is None or l.production is not None or l.observed_receipts!=rs:raise _Refuse('omitted_current_observed_seed')
        terminal=tuple(p for p in active.values() if p.lead is None);reuse=e.reusable(terminal);cache={}
        for p in terminal:
            for v in endpoints(a,p.suffix,reuse,cache):
                e.state()
                if LeftState(p.head,v) not in links:raise _Refuse('omitted_terminal_seed')
        # Every active reverse production is closed over every reached value.
        # The reverse index is only declarations, not the global HKB graph.
        if e.global_suffix:
            # Independent relational union closure. Each grounded lead value
            # is included once, then deterministic insertion-order frontiers
            # are propagated once per suffix position; no producer DFS state.
            groups=defaultdict(dict)
            for x in links:e.state();groups[x.predicate][x.object]=None
            for p in active.values():
                if p.lead is None:continue
                front=groups[p.lead]
                for pred in p.suffix:
                    nxt={}
                    for u in front:
                        vs=e.read(u,pred);e.state(len(vs))
                        for v in vs:
                            if v not in nxt and len(nxt)>=budget.max_values:raise _Stop('frontier_limit')
                            nxt[v]=None
                    front=nxt
                    if not front:break
                for v in front:
                    e.state()
                    if LeftState(p.head,v) not in links:raise _Refuse('missing_enabled_product_state')
        else:
            reuse_by={h:e.reusable(ls) for h,ls in reverse.items()} if e.shared_suffix else {}
            for x in links:
                e.state();cache={}
                for p in reverse[x.predicate]:
                    for v in endpoints(x.object,p.suffix,reuse_by.get(x.predicate,()),cache):
                        e.state()
                        if LeftState(p.head,v) not in links:raise _Refuse('missing_enabled_product_state')
        e.charge(len(links));expected={x.object:l for x,l in links.items() if x.predicate==root};seen=set();previous=None
        for v in result.values:
            if type(v) is not LeftValue:raise _Refuse('value_type')
            e.state();l=expected.get(v.object)
            if l is None or v.object in seen or (previous is not None and v.object<=previous) or type(v.rank) is not int or v.rank!=l.rank or v.status!=('observed' if l.production is None else 'conditional_law'):raise _Refuse('output_witness_mismatch')
            seen.add(v.object);previous=v.object
        e.charge(len(expected)+len(e.missing)*(1+len(e.missing).bit_length()))
        if seen!=expected.keys():raise _Refuse('output_not_exact')
        if tuple(sorted(e.missing))!=result.missing_guards:raise _Refuse('missing_guard_mismatch')
        status='unknown' if not seen else 'fact' if all(l.production is None for l in expected.values()) else 'conditional_derived'
        if status!=result.status:raise _Refuse('status_mismatch')
        before_capture=e.engine.work;signatures=_capture_slots(e.slots,e.charge) if capture_slots else None
        return LeftVerification(True,'ranked_fixed_root_product_and_current_transition_closure',e.engine.work,e.prefix_hits,signatures,e.engine.work-before_capture)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:return LeftVerification(False,str(ex),e.engine.work,e.prefix_hits)

def certified_left_regular_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),shared_suffix=False,global_suffix=False):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=left_regular(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget,shared_suffix=shared_suffix,global_suffix=global_suffix)
    if not r.complete:return LeftCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_left_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return LeftCertified('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return LeftCertified(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)

def expand_left_regular_witness(result:LeftResult,object:str,*,max_steps=4096):
    """Bounded explicit witness expansion after successful current verifier."""
    if type(max_steps) is not int or not 0<=max_steps<=16384 or not result.complete:raise ValueError('invalid expansion limit/result')
    if len(result.tree)+len(result.values)>16384:raise ValueError('lookup hard cap')
    tree={l.state:l for l in result.tree};val=next((v for v in result.values if v.object==object),None)
    if val is None:raise ValueError('unknown output')
    a=result.query.subject;x=LeftState(result.query.predicate,object);route=[];seen=set()
    while True:
        if x in seen or len(route)>=max_steps:raise ValueError('cyclic or over-budget route')
        seen.add(x);l=tree[x];route.append(l)
        if l.parent is None:break
        x=l.parent
    out=[]
    def add(a,p,b,rank,kind,law=None,rs=(),children=(),guard=None):
        if len(out)>=max_steps:raise ValueError('expansion step cap')
        i=len(out);out.append(RegularWitnessStep(a,p,b,rank,kind,law,rs,children,guard));return i
    def obs(h):return add(h.subject,h.predicate,h.object,0,'observed',rs=h.receipts)
    def prod(l,prior=None):
        children=((prior,) if prior is not None else ())+tuple(obs(h) for h in l.hops);g=obs(l.guard) if l.guard is not None else None
        rank=1+max([out[i].rank for i in children]+([0] if g is not None else []))
        return add(a,l.state.predicate,l.state.object,rank,'conditional_law',l.production,children=children,guard=g)
    first=route[-1];previous=add(a,first.state.predicate,first.state.object,0,'observed',rs=first.observed_receipts) if first.production is None else prod(first)
    for l in reversed(route[:-1]):previous=prod(l,previous)
    assert out[previous].rank==val.rank and (out[previous].subject,out[previous].predicate,out[previous].object)==(a,result.query.predicate,object)
    return tuple(out)
