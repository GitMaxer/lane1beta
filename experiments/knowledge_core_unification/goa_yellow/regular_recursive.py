"""Bounded typed right-linear positive recursive product automaton.

Each relevant rule is either h <- extensional path or h <- extensional
prefix, nonterminal (possibly empty prefix). Actual observed head values
are independent accepting seeds. Observed functional guards are tests only.
This query-local compressed finite reachability result is conditional,
not an HKB fact, source-support assertion, geometry or execution permission.
"""
from collections import deque
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .recursive_reasoning import RecursiveBudget,_Engine,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .extraction import _edge
from .slot_signatures import SlotSignature,capture_slots as _capture_slots

@dataclass(frozen=True,order=True)
class ProductState:
    subject:str
    predicate:str

@dataclass(frozen=True)
class Production:
    key:str
    head:str
    prefix:tuple[str,...]
    tail:str|None
    guard:tuple[str,str]|None

@dataclass(frozen=True)
class ObservedHop:
    subject:str
    predicate:str
    object:str
    receipts:tuple[Receipt,...]

@dataclass(frozen=True)
class ProductLink:
    state:ProductState
    parent:ProductState|None
    depth:int
    production:str|None=None
    hops:tuple[ObservedHop,...]=()
    guard:ObservedHop|None=None

@dataclass(frozen=True)
class RegularValue:
    object:str
    status:str
    terminal:ProductState
    rank:int
    production:str|None=None
    hops:tuple[ObservedHop,...]=()
    guard:ObservedHop|None=None
    observed_receipts:tuple[Receipt,...]=()

@dataclass(frozen=True)
class RegularResult:
    status:str
    reason:str
    query:Query
    pin:object
    productions:tuple[Production,...]
    tree:tuple[ProductLink,...]
    values:tuple[RegularValue,...]
    missing_guards:tuple[tuple[str,str],...]
    work:int
    rows:int
    slots:int
    states:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class RegularVerification:
    ok:bool
    reason:str
    work:int
    slot_signatures:tuple[SlotSignature,...]|None=None
    capture_work:int=0

@dataclass(frozen=True)
class RegularCertified:
    status:str
    reason:str
    result:RegularResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _Ineligible(Exception):pass

class _Regular:
    def __init__(self,binding,world,pin,query,laws,budget,catalog_budget):
        self.engine=_Engine(binding,world,pin,query,laws,budget,'delta',catalog_budget)
        self.world,self.pin,self.q,self.b=world,pin,query,budget
        self.productions=();self.by={};self.actual_laws={};self.slots={};self.rows=self.states=0;self.tree={};self.out={};self.missing=set()
    def charge(self,n=1):self.engine.charge(n)
    def state(self,n=1):
        self.charge(n)
        if n>self.b.max_states-self.states:raise _Stop('state_limit')
        self.states+=n
    def preflight(self):
        self.engine.preflight();by=self.engine.byhead;heads={h for h,ls in by.items() if ls};self.charge(len(by));prods=[]
        if self.q.predicate not in heads:raise _Ineligible('no_intensional_query')
        for h,ls in by.items():
            for l in ls:
                self.charge(1+len(l.path));positions=[i for i,p in enumerate(l.path) if p in heads]
                if positions and positions!=[len(l.path)-1]:raise _Ineligible('non_right_linear_body')
                tail=l.path[-1] if positions else None;prefix=l.path[:-1] if positions else l.path
                if any(self.engine.role(p).functional for p in (h,*prefix, *((tail,) if tail else ()))):raise _Ineligible('functional_path_role')
                prods.append(Production(l.key,h,prefix,tail,l.guard));self.actual_laws[l.key]=l
        self.charge(len(prods)*(1+len(prods).bit_length()));self.productions=tuple(sorted(prods,key=lambda p:p.key))
        for p in self.productions:self.by.setdefault(p.head,[]).append(p)
    def read(self,a,p):
        self.charge();key=a,p
        if key in self.slots:return self.slots[key]
        if len(self.slots)>=self.b.max_demands:raise _Stop('slot_limit')
        role=self.engine.role(p)
        if self.world.entities.get(a)!=role.domain:raise _Refuse('slot_type')
        self.charge();rows=self.world.lookup(self.pin.context,a,p)
        if type(rows) is not tuple:raise _Refuse('invalid_lookup')
        if len(rows)>self.b.max_rows-self.rows:raise _Stop('row_limit')
        self.charge(len(rows));group={}
        for row in rows:
            self.engine.require_fact(row)
            ed=_edge(self.world,row,a,p,self.pin.context,self.pin.scope_version,role)
            group.setdefault(ed.object,[]).append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
        self.rows+=len(rows)
        if role.functional and len(group)>1:raise _Refuse('observed_functional_conflict')
        self.charge(len(group));data={v:tuple(rs) for v,rs in group.items()};self.slots[key]=data;return data
    def guard(self,a,p):
        self.state(1+len(p.prefix)+int(p.tail is not None)+int(p.guard is not None));self.world.check(self.actual_laws[p.key],a)
        if p.guard is None:return True,None
        gp,gv=p.guard;vs=self.read(a,gp)
        if not vs:self.missing.add((a,gp))
        if gv not in vs:return False,None
        return True,ObservedHop(a,gp,gv,vs[gv])
    def paths(self,a,prefix):
        front={a:()}
        for pred in prefix:
            nxt={}
            for u,path in front.items():
                for v,rs in self.read(u,pred).items():
                    self.state()
                    if v not in nxt:
                        if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                        self.charge(len(path)+1);nxt[v]=path+(ObservedHop(u,pred,v,rs),)
            front=nxt
            if not front:break
        return front
    def add_link(self,l):
        self.state(1+len(l.hops)+sum(len(h.receipts) for h in l.hops)+(len(l.guard.receipts)+1 if l.guard else 0))
        if len(self.tree)+len(self.out)>=self.b.max_values or l.depth>self.b.max_rank:raise _Stop('product_or_rank_limit')
        self.tree[l.state]=l
    def add_value(self,v):
        self.state(1+len(v.hops)+sum(len(h.receipts) for h in v.hops)+len(v.observed_receipts)+(len(v.guard.receipts)+1 if v.guard else 0))
        if len(self.tree)+len(self.out)>=self.b.max_values or v.rank>self.b.max_rank:raise _Stop('output_or_rank_limit')
        self.out[v.object]=v
    def evaluate(self):
        root=ProductState(self.q.subject,self.q.predicate);self.add_link(ProductLink(root,None,0));todo=deque([root])
        while todo:
            x=todo.popleft();self.state();depth=self.tree[x].depth
            for v,rs in self.read(x.subject,x.predicate).items():
                self.state()
                if v not in self.out:self.add_value(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            for p in self.by[x.predicate]:
                active,g=self.guard(x.subject,p)
                if not active:continue
                for v,hops in self.paths(x.subject,p.prefix).items():
                    self.state()
                    if p.tail is None:
                        if v not in self.out:self.add_value(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                    else:
                        dest=ProductState(v,p.tail)
                        if dest not in self.tree:self.add_link(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)
    def run(self):
        complete=False;tree=();values=()
        try:
            self.preflight();self.evaluate();self.charge(len(self.out)*(1+len(self.out).bit_length())+len(self.tree)+len(self.missing)*(1+len(self.missing).bit_length()))
            tree=tuple(self.tree.values());values=tuple(self.out[v] for v in sorted(self.out));complete=True
            status='unknown' if not values else 'fact' if all(v.status=='observed' for v in values) else 'conditional_derived';reason='exact_typed_right_linear_product_closure'
        except _Ineligible as e:status='ineligible';reason=str(e)
        except _Stop as e:status='hypothesis';reason=str(e)
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';reason=str(e)
        return RegularResult(status,reason,self.q,self.pin,self.productions,tree,values,tuple(sorted(self.missing)),self.engine.work,self.rows,len(self.slots),self.states,complete)

def regular_recursive(binding,world,pin,query:Query,laws:tuple,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    return _Regular(binding,world,pin,query,laws,budget,catalog_budget).run()

def verify_regular(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),capture_slots=False):
    """Independent rooted product-state soundness + all-transition closure.

    Reconstructs every enabled endpoint set from current HKB slots, without
    building the producer's witness paths or repeated IDB value propagation.
    """
    if type(capture_slots) is not bool:raise ValueError('invalid slot capture flag')
    e=_Regular(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not RegularResult or result.pin!=pin or result.query!=query or not result.complete or result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived','unknown'):raise _Refuse('invalid_result')
        if len(result.tree)+len(result.values)>budget.max_values:raise _Stop('value_limit')
        e.preflight()
        if result.productions!=e.productions:raise _Refuse('production_mismatch')
        byid={p.key:p for p in e.productions};root=ProductState(query.subject,query.predicate);links={}
        def guard_witness(a,p,claimed):
            active,actual=e.guard(a,p)
            if not active or actual!=claimed:raise _Refuse('guard_witness_mismatch')
        def path_witness(a,p,hops):
            if type(hops) is not tuple or len(hops)!=len(p.prefix):raise _Refuse('path_length')
            current=a
            for role,h in zip(p.prefix,hops):
                if type(h) is not ObservedHop:raise _Refuse('hop_type')
                e.state(1+len(h.receipts))
                if h.subject!=current or h.predicate!=role or not h.receipts or e.read(current,role).get(h.object)!=h.receipts:raise _Refuse('hop_receipt_mismatch')
                current=h.object
            return current
        for l in result.tree:
            if type(l) is not ProductLink or type(l.state) is not ProductState:raise _Refuse('link_type')
            e.state()
            if l.state in links or type(l.depth) is not int or not 0<=l.depth<=budget.max_rank:raise _Refuse('duplicate_or_invalid_depth')
            if l.parent is None:
                if l.state!=root or l.depth or l.production is not None or l.hops or l.guard is not None:raise _Refuse('root_shape')
            else:
                parent=links.get(l.parent);p=byid.get(l.production)
                if parent is None or l.depth!=parent.depth+1 or p is None or p.head!=l.parent.predicate or p.tail!=l.state.predicate:raise _Refuse('invalid_product_parent')
                guard_witness(l.parent.subject,p,l.guard)
                if path_witness(l.parent.subject,p,l.hops)!=l.state.subject:raise _Refuse('product_endpoint_mismatch')
            links[l.state]=l
        if root not in links:raise _Refuse('missing_root')
        # Independent final state-set closure (not BFS or producer paths).
        endpoints=set();direct=e.read(root.subject,root.predicate)
        for x in links:
            e.state();ob=e.read(x.subject,x.predicate);e.charge(len(ob))
            for v in ob:
                if v not in endpoints and len(endpoints)>=budget.max_values:raise _Stop('output_limit')
                endpoints.add(v)
            for p in e.by[x.predicate]:
                active,_=e.guard(x.subject,p)
                if not active:continue
                front={x.subject}
                for pred in p.prefix:
                    nxt=set();e.charge(len(front)*(1+len(front).bit_length()))
                    for u in sorted(front):
                        vs=e.read(u,pred);e.state(len(vs))
                        for v in vs:
                            if v not in nxt and len(nxt)>=budget.max_values:raise _Stop('frontier_limit')
                            nxt.add(v)
                    front=nxt
                    if not front:break
                e.state(len(front))
                if p.tail is None:
                    for v in front:
                        if v not in endpoints and len(endpoints)>=budget.max_values:raise _Stop('output_limit')
                        endpoints.add(v)
                else:
                    for v in front:
                        if ProductState(v,p.tail) not in links:raise _Refuse('missing_enabled_product_state')
        seen=set();previous=None
        for v in result.values:
            if type(v) is not RegularValue:raise _Refuse('value_type')
            e.state(1+len(v.observed_receipts))
            if v.terminal not in links or v.object in seen or (previous is not None and v.object<=previous) or type(v.rank) is not int or not 0<=v.rank<=budget.max_rank:raise _Refuse('invalid_output')
            seen.add(v.object);previous=v.object;link=links[v.terminal];status='observed' if v.object in direct else 'conditional_law'
            if v.status!=status:raise _Refuse('observed_status_mismatch')
            if v.production is None:
                if v.hops or v.guard is not None or not v.observed_receipts or e.read(v.terminal.subject,v.terminal.predicate).get(v.object)!=v.observed_receipts or v.rank!=link.depth:raise _Refuse('observed_terminal_witness')
            else:
                p=byid.get(v.production)
                if p is None or p.head!=v.terminal.predicate or p.tail is not None or v.observed_receipts or v.rank!=link.depth+1:raise _Refuse('terminal_production_witness')
                guard_witness(v.terminal.subject,p,v.guard)
                if path_witness(v.terminal.subject,p,v.hops)!=v.object:raise _Refuse('terminal_endpoint_mismatch')
            if status=='observed' and (v.terminal!=root or v.production is not None):raise _Refuse('root_observation_not_preserved')
        e.charge(len(endpoints)+len(e.missing)*(1+len(e.missing).bit_length()))
        if seen!=endpoints:raise _Refuse('output_not_exact')
        if tuple(sorted(e.missing))!=result.missing_guards:raise _Refuse('missing_guard_mismatch')
        expected='unknown' if not seen else 'fact' if seen<=direct.keys() else 'conditional_derived'
        if expected!=result.status:raise _Refuse('status_mismatch')
        before_capture=e.engine.work;signatures=_capture_slots(e.slots,e.charge) if capture_slots else None
        return RegularVerification(True,'ranked_rooted_product_and_current_transition_closure',e.engine.work,signatures,e.engine.work-before_capture)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:return RegularVerification(False,str(ex),e.engine.work)

def certified_regular_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return RegularCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return RegularCertified('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return RegularCertified(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)

@dataclass(frozen=True)
class RegularWitnessStep:
    subject:str
    predicate:str
    object:str
    rank:int
    kind:str
    law:str|None=None
    receipts:tuple[Receipt,...]=()
    children:tuple[int,...]=()
    guard:int|None=None

def expand_regular_witness(result:RegularResult,object:str,*,max_steps=4096):
    """Bounded diagnostic expansion after successful current verification."""
    if type(max_steps) is not int or not 0<=max_steps<=16384 or not result.complete:raise ValueError('invalid expansion limit/result')
    if len(result.tree)+len(result.values)>16384:raise ValueError('lookup hard cap')
    tree={l.state:l for l in result.tree};val=next((v for v in result.values if v.object==object),None)
    if val is None:raise ValueError('unknown output')
    route=[];x=val.terminal;seen=set()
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
    def production(state,key,hops,guard,tail=None):
        children=tuple(obs(h) for h in hops)+((tail,) if tail is not None else ());g=obs(guard) if guard is not None else None
        rank=1+max([out[i].rank for i in children]+([0] if g is not None else []))
        return add(state.subject,state.predicate,object,rank,'conditional_law',key,children=children,guard=g)
    if val.production is None:previous=add(val.terminal.subject,val.terminal.predicate,object,0,'observed',rs=val.observed_receipts)
    else:previous=production(val.terminal,val.production,val.hops,val.guard)
    for l in route[:-1]:previous=production(l.parent,l.production,l.hops,l.guard,previous)
    assert out[previous].rank==val.rank and (out[previous].subject,out[previous].predicate,out[previous].object)==(result.query.subject,result.query.predicate,object)
    return tuple(out)
