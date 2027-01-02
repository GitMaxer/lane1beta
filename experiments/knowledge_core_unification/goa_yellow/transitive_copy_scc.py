"""Exact nonlinear transitive copy-SCC specialization, detached GOA.

Every relevant intensional role is homogeneous set-valued T->T. Unguarded
unary copy declarations form one strongly connected directed graph; at least
one unguarded binary pure-intensional composition exists. Other relevant
rules are unguarded pure-intensional concatenations or typed extensional
terminal paths with optional observed-only guards. No mixed rules, guarded
copy/concat, omitted competing declarations or functional intensional role.

All copied relations equal in the least fixed point and binary closure makes
this common relation the nonempty transitive closure of actual observed role
rows plus current enabled terminal edges. Query-local rooted forest, actual
base witnesses, independent reachable-base closure certificate. No global
index, cyclic self-support, HKB authority or writes.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .proofs import Query,Receipt,MAX_WORK
from .nested_reasoning import Claim
from .recursive_reasoning import RecursiveBudget,_Engine,_Stop,_Refuse,RankedNode
from .law_catalog import CatalogBudget,CatalogPin
from .regular_recursive import ObservedHop
from .extraction import _edge

@dataclass(frozen=True,order=True)
class CopyDeclaration:
    key:str
    body:str
    head:str

@dataclass(frozen=True,order=True)
class ConcatenationDeclaration:
    key:str
    head:str
    path:tuple[str,...]

@dataclass(frozen=True,order=True)
class TerminalDeclaration:
    key:str
    head:str
    path:tuple[str,...]
    guard:tuple[str,str]|None

@dataclass(frozen=True)
class TransitiveSCCShape:
    representative:str
    roles:tuple[str,...]
    copies:tuple[CopyDeclaration,...]
    concatenations:tuple[ConcatenationDeclaration,...]
    terminals:tuple[TerminalDeclaration,...]
    binary_law:str
    to_representative:tuple[tuple[str,tuple[str,...]],...]
    from_representative:tuple[tuple[str,tuple[str,...]],...]
    composition_rank_cost:int

@dataclass(frozen=True)
class BaseEdgeWitness:
    role:str
    law:str|None
    hops:tuple[ObservedHop,...]
    guard:ObservedHop|None=None

@dataclass(frozen=True)
class TransitiveLink:
    entity:str
    parent:str|None
    edge:BaseEdgeWitness|None
    depth:int
    max_base_rank:int
    rank_bound:int

@dataclass(frozen=True)
class RootCycle:
    parent:str
    edge:BaseEdgeWitness
    depth:int
    max_base_rank:int
    rank_bound:int

@dataclass(frozen=True)
class TransitiveValue:
    object:str
    status:str
    rank_bound:int

@dataclass(frozen=True)
class TransitiveSCCResult:
    status:str
    reason:str
    pin:object
    query:Query
    shape:TransitiveSCCShape|None
    tree:tuple[TransitiveLink,...]
    root_cycle:RootCycle|None
    values:tuple[TransitiveValue,...]
    missing_guards:tuple[tuple[str,str],...]
    work:int
    rows:int
    slots:int
    states:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class TransitiveSCCVerification:
    ok:bool
    reason:str
    work:int

@dataclass(frozen=True)
class TransitiveSCCCertified:
    status:str
    reason:str
    result:TransitiveSCCResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _Ineligible(Exception):pass


def _bound(depth,max_base,compose):
    return max_base+compose*(depth-1).bit_length() if depth else 0


class _Transitive:
    def __init__(self,binding,world,pin,query,laws,budget,catalog_budget):
        self.engine=_Engine(binding,world,pin,query,laws,budget,'delta',catalog_budget)
        self.world,self.pin,self.q,self.b=world,pin,query,budget
        self.shape=None;self.slots={};self.rows=self.states=0;self.missing=set();self.tree={};self.cycle=None;self.out={};self.to={};self.fr={};self.term={};self.actual_laws={}
    def charge(self,n=1):self.engine.charge(n)
    def state(self,n=1):
        self.charge(n)
        if self.states+n>self.b.max_states:raise _Stop('state_limit')
        self.states+=n
    def preflight(self):
        if type(self.q) is not Query or self.q.object is not None:raise _Refuse('open_typed_query_required')
        self.engine.preflight();by=self.engine.byhead;heads={h for h,ls in by.items() if ls};self.charge(len(by)+len(heads)*(1+len(heads).bit_length()))
        rep=self.q.predicate
        if len(heads)<2 or rep not in heads:raise _Ineligible('nontrivial_copy_SCC_required')
        kind=self.engine.role(rep).domain
        for h in heads:
            self.charge();r=self.engine.role(h)
            if r.functional or (r.domain,r.target)!=(kind,kind):raise _Ineligible('homogeneous_set_valued_heads_required')
        copies=[];cats=[];terms=[];outgoing=defaultdict(list);incoming=defaultdict(list)
        for h in sorted(heads):
            for l in by[h]:
                self.charge(1+len(l.path));self.actual_laws[l.key]=l;inner=all(p in heads for p in l.path);outer=all(p not in heads for p in l.path)
                if inner:
                    if l.guard:raise _Ineligible('guarded_copy_or_concatenation_unqualified')
                    if len(l.path)==1:
                        c=CopyDeclaration(l.key,l.path[0],h);copies.append(c);outgoing[c.body].append(c);incoming[c.head].append(c)
                    else:cats.append(ConcatenationDeclaration(l.key,h,l.path))
                elif outer:
                    # Generic typed preflight already checked every path and
                    # observed functional guard. Actual functional terminals
                    # remain supported only when current slot unambiguous.
                    t=TerminalDeclaration(l.key,h,l.path,l.guard);terms.append(t);self.term[t.key]=t
                else:raise _Ineligible('mixed_intensional_extensional_rule_unqualified')
        if not any(len(c.path)==2 for c in cats):raise _Ineligible('binary_concatenation_required')
        self.charge(sum(len(x)*(1+len(x).bit_length()) for x in (copies,cats,terms)));copies.sort();cats.sort();terms.sort()
        for ix in (outgoing,incoming):
            for k,ls in ix.items():self.charge(len(ls)*(1+len(ls).bit_length()));ls.sort()
        # Two explicit rooted copy traversals prove all role pairs mutually
        # reachable; shortest deterministic inbound / outbound copy paths.
        def routes(reverse):
            paths={rep:()};todo=deque([rep]);ix=incoming if reverse else outgoing
            while todo:
                h=todo.popleft();self.charge()
                for c in ix[h]:
                    self.charge();v=c.body if reverse else c.head
                    if v not in paths:
                        self.charge(1+len(paths[h]));paths[v]=(c.key,)+paths[h] if reverse else paths[h]+(c.key,);todo.append(v)
            if paths.keys()!=heads:raise _Ineligible('copy_graph_not_strongly_connected')
            return paths
        self.to,self.fr=routes(True),routes(False);binary=next(c for c in cats if len(c.path)==2)
        compose=1+max(len(self.fr[binary.path[0]]),len(self.fr[binary.path[1]]))+len(self.to[binary.head]);self.charge(len(heads)*2)
        self.shape=TransitiveSCCShape(rep,tuple(sorted(heads)),tuple(copies),tuple(cats),tuple(terms),binary.key,tuple(sorted(self.to.items())),tuple(sorted(self.fr.items())),compose)
    def read(self,a,p):
        self.charge();key=a,p
        if key in self.slots:return self.slots[key]
        if len(self.slots)>=self.b.max_demands:raise _Stop('slot_limit')
        role=self.engine.role(p)
        if self.world.entities.get(a)!=role.domain:raise _Refuse('ill_typed_slot')
        self.charge();rows=self.world.lookup(self.pin.context,a,p)
        if type(rows) is not tuple:raise _Refuse('invalid_lookup')
        if len(rows)>self.b.max_rows-self.rows:raise _Stop('row_limit')
        self.charge(len(rows));group={};last=None
        for row in rows:
            self.engine.require_fact(row)
            ed=_edge(self.world,row,a,p,self.pin.context,self.pin.scope_version,role)
            if last is not None and ed.id<=last:raise _Refuse('noncanonical_actual_slot')
            last=ed.id;group.setdefault(ed.object,[]).append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
        self.rows+=len(rows)
        if role.functional and len(group)>1:raise _Refuse('observed_functional_conflict')
        self.charge(len(group));data={v:tuple(rs) for v,rs in group.items()};self.slots[key]=data;return data
    def guard(self,a,t):
        self.state(1+len(t.path)+int(t.guard is not None));self.world.check(self.actual_laws[t.key],a)
        if t.guard is None:return True,None
        p,v=t.guard;g=self.read(a,p)
        if not g:self.missing.add((a,p))
        if v not in g:return False,None
        return True,ObservedHop(a,p,v,g[v])
    def base_edges(self,a):
        # Root direct actual query role wins over all alternative witnesses.
        out={};rep=self.shape.representative
        for p in (rep,*[x for x in self.shape.roles if x!=rep]):
            for v,rs in self.read(a,p).items():
                self.state(1+len(rs))
                if v not in out:
                    if len(out)>=self.b.max_values:raise _Stop('base_endpoint_limit')
                    out[v]=BaseEdgeWitness(p,None,(ObservedHop(a,p,v,rs),))
        for t in self.shape.terminals:
            active,guard=self.guard(a,t)
            if not active:continue
            front={a:()}
            for p in t.path:
                nxt={}
                for u,hs in front.items():
                    for v,rs in self.read(u,p).items():
                        self.state(1+len(rs))
                        if v not in nxt:
                            if len(nxt)>=self.b.max_values:raise _Stop('terminal_frontier_limit')
                            self.charge(len(hs)+1);nxt[v]=hs+(ObservedHop(u,p,v,rs),)
                front=nxt
                if not front:break
            for v,hs in front.items():
                self.state()
                if v not in out:
                    if len(out)>=self.b.max_values:raise _Stop('base_endpoint_limit')
                    out[v]=BaseEdgeWitness(t.head,t.key,hs,guard)
        if len(out)>self.b.max_values:raise _Stop('base_endpoint_limit')
        return out
    def base_rank(self,w):return int(w.law is not None)+len(self.to[w.role])
    def rank(self,parent,w):
        self.charge();d=parent.depth+1;mx=max(parent.max_base_rank,self.base_rank(w));rank=_bound(d,mx,self.shape.composition_rank_cost)
        if rank>self.b.max_rank:raise _Stop('rank_bound_limit')
        return d,mx,rank
    def evaluate(self):
        q=self.q.subject
        if self.b.max_values<1:raise _Stop('tree_limit')
        self.tree[q]=TransitiveLink(q,None,None,0,0,0);todo=deque([q]);self.state()
        while todo:
            a=todo.popleft();self.state();parent=self.tree[a]
            for v,w in self.base_edges(a).items():
                self.state()
                if v==q:
                    if self.cycle is None:
                        if len(self.tree)+1>self.b.max_values:raise _Stop('root_cycle_limit')
                        d,mx,rank=self.rank(parent,w);self.cycle=RootCycle(a,w,d,mx,rank)
                elif v not in self.tree:
                    if len(self.tree)+int(self.cycle is not None)>=self.b.max_values:raise _Stop('tree_limit')
                    d,mx,rank=self.rank(parent,w);self.tree[v]=TransitiveLink(v,a,w,d,mx,rank);todo.append(v)
        direct=self.read(q,self.q.predicate)
        for v,l in self.tree.items():
            self.state()
            if v==q:
                if self.cycle is None:continue
                rank=self.cycle.rank_bound
            else:rank=l.rank_bound
            if len(self.tree)+len(self.out)+int(self.cycle is not None)>=self.b.max_values:raise _Stop('value_limit')
            self.out[v]=TransitiveValue(v,'observed' if v in direct else 'conditional_law',rank)
    def run(self):
        try:
            self.preflight();self.evaluate();self.charge(len(self.out)*(1+len(self.out).bit_length())+len(self.tree)+len(self.missing)*(1+len(self.missing).bit_length()))
            values=tuple(self.out[v] for v in sorted(self.out));tree=tuple(self.tree.values());missing=tuple(sorted(self.missing));status='unknown' if not values else 'fact' if all(v.status=='observed' for v in values) else 'conditional_derived'
            return TransitiveSCCResult(status,'exact_nonlinear_copy_SCC_transitive_closure',self.pin,self.q,self.shape,tree,self.cycle,values,missing,self.engine.work,self.rows,len(self.slots),self.states,True)
        except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
            status='ineligible' if isinstance(ex,_Ineligible) else 'hypothesis' if isinstance(ex,_Stop) else 'refused'
            return TransitiveSCCResult(status,str(ex),self.pin,self.q,self.shape,(),None,(),(),self.engine.work,self.rows,len(self.slots),self.states,False)


def transitive_scc_read(binding,world,pin,query,laws,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    return _Transitive(binding,world,pin,query,laws,budget,catalog_budget).run()


def _shape_guard(s,b,charge):
    if type(s) is not TransitiveSCCShape or type(s.representative) is not str or type(s.binary_law) is not str or type(s.composition_rank_cost) is not int or s.composition_rank_cost<1:raise _Refuse('invalid_SCC_shape')
    def texts(xs,cap):
        if type(xs) is not tuple or len(xs)>cap:raise _Refuse('invalid_SCC_shape_tuple')
        charge(1+len(xs))
        if not all(type(x) is str for x in xs):raise _Refuse('invalid_SCC_shape_label')
    texts(s.roles,b.max_laws)
    if not all(type(x) is tuple for x in (s.copies,s.concatenations,s.terminals,s.to_representative,s.from_representative)) or len(s.copies)+len(s.concatenations)+len(s.terminals)>b.max_laws or len(s.to_representative)>b.max_laws or len(s.from_representative)>b.max_laws:raise _Refuse('invalid_SCC_shape_declarations')
    charge(len(s.copies)+len(s.concatenations)+len(s.terminals)+len(s.to_representative)+len(s.from_representative))
    for c in s.copies:
        if type(c) is not CopyDeclaration or not all(type(x) is str for x in (c.key,c.body,c.head)):raise _Refuse('invalid_copy_declaration')
    for c in s.concatenations:
        if type(c) is not ConcatenationDeclaration or not all(type(x) is str for x in (c.key,c.head)) or type(c.path) is not tuple or not 2<=len(c.path)<=4:raise _Refuse('invalid_concat_declaration')
        texts(c.path,4)
    for t in s.terminals:
        if type(t) is not TerminalDeclaration or not all(type(x) is str for x in (t.key,t.head)) or type(t.path) is not tuple or not 1<=len(t.path)<=4:raise _Refuse('invalid_terminal_declaration')
        texts(t.path,4)
        if t.guard is not None:
            if type(t.guard) is not tuple or len(t.guard)!=2:raise _Refuse('invalid_terminal_guard')
            texts(t.guard,2)
    for routes in (s.to_representative,s.from_representative):
        for x in routes:
            if type(x) is not tuple or len(x)!=2 or type(x[0]) is not str:raise _Refuse('invalid_copy_route')
            texts(x[1],b.max_laws)


def _receipts_shape(rs,b,charge):
    if type(rs) is not tuple or not 1<=len(rs)<=b.max_rows:raise _Refuse('invalid_actual_receipts')
    charge(len(rs))
    if not all(type(x) is Receipt and all(type(y) is str for y in (x.id,x.source,x.version,x.scope_version)) for x in rs):raise _Refuse('invalid_actual_receipt_type')


def _hop_shape(h,b,charge):
    charge()
    if type(h) is not ObservedHop or not all(type(x) is str for x in (h.subject,h.predicate,h.object)):raise _Refuse('invalid_actual_hop')
    _receipts_shape(h.receipts,b,charge)


def _edge_shape(w,b,charge):
    charge()
    if type(w) is not BaseEdgeWitness or type(w.role) is not str or w.law is not None and type(w.law) is not str or type(w.hops) is not tuple or not 1<=len(w.hops)<=4:raise _Refuse('invalid_base_edge_witness')
    for h in w.hops:_hop_shape(h,b,charge)
    if w.guard is not None:_hop_shape(w.guard,b,charge)


def _verify_edge(e,a,v,w):
    _edge_shape(w,e.b,e.charge)
    if w.role not in e.shape.roles:raise _Refuse('invalid_base_edge_role')
    def hop(x,subject,pred):
        if x.subject!=subject or x.predicate!=pred:raise _Refuse('invalid_actual_base_hop')
        e.state(1+len(x.receipts))
        if e.read(subject,pred).get(x.object)!=x.receipts:raise _Refuse('actual_base_receipt_mismatch')
        return x.object
    if w.law is None:
        if len(w.hops)!=1 or w.guard is not None or hop(w.hops[0],a,w.role)!=v:raise _Refuse('invalid_observed_base_edge')
    else:
        t=e.term.get(w.law)
        if t is None or t.head!=w.role or len(w.hops)!=len(t.path):raise _Refuse('unknown_or_wrong_terminal_law')
        active,actual=e.guard(a,t)
        if not active or actual!=w.guard:raise _Refuse('terminal_guard_mismatch')
        u=a
        for p,x in zip(t.path,w.hops):u=hop(x,u,p)
        if u!=v:raise _Refuse('terminal_endpoint_mismatch')


def verify_transitive_scc(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent rooted-rank soundness and complete current reachable base
    closure, not producer BFS, no repeated relation materialization."""
    e=_Transitive(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not TransitiveSCCResult or type(result.pin) is not CatalogPin or type(result.query) is not Query or result.pin!=pin or result.query!=query or result.complete is not True or result.execution_permitted is not False or result.write_permitted is not False or result.hkb_support_qualified is not False or result.status not in ('fact','conditional_derived','unknown') or type(result.tree) is not tuple or type(result.values) is not tuple or type(result.missing_guards) is not tuple:raise _Refuse('invalid_result')
        if len(result.tree)+len(result.values)+int(result.root_cycle is not None)>budget.max_values or len(result.missing_guards)>budget.max_demands:raise _Stop('value_or_missing_guard_limit')
        _shape_guard(result.shape,budget,e.charge);e.charge(len(result.missing_guards))
        if not all(type(x) is tuple and len(x)==2 and all(type(v) is str for v in x) for x in result.missing_guards):raise _Refuse('invalid_missing_guard_labels')
        e.preflight();s=e.shape;q=query.subject
        if s!=result.shape:raise _Refuse('shape_mismatch')
        links={}
        for l in result.tree:
            e.state()
            if type(l) is not TransitiveLink or type(l.entity) is not str or l.parent is not None and type(l.parent) is not str or l.entity in links or not all(type(v) is int and v>=0 for v in (l.depth,l.max_base_rank,l.rank_bound)):raise _Refuse('invalid_tree_link')
            if l.parent is None:
                if l.entity!=q or l.edge is not None or (l.depth,l.max_base_rank,l.rank_bound)!=(0,0,0):raise _Refuse('invalid_root_sentinel')
            else:
                parent=links.get(l.parent)
                if parent is None or l.entity==q:raise _Refuse('invalid_tree_parent')
                _verify_edge(e,l.parent,l.entity,l.edge)
                if (l.depth,l.max_base_rank,l.rank_bound)!=e.rank(parent,l.edge):raise _Refuse('tree_rank_bound_mismatch')
            links[l.entity]=l
        if q not in links:raise _Refuse('missing_root_sentinel')
        if result.root_cycle is not None:
            c=result.root_cycle;e.state()
            if type(c) is not RootCycle or type(c.parent) is not str or c.parent not in links or not all(type(v) is int and v>=0 for v in (c.depth,c.max_base_rank,c.rank_bound)):raise _Refuse('invalid_root_cycle')
            _verify_edge(e,c.parent,q,c.edge)
            if (c.depth,c.max_base_rank,c.rank_bound)!=e.rank(links[c.parent],c.edge):raise _Refuse('root_cycle_rank_mismatch')
        # Independent current complete base endpoints; enumerate all terminal
        # alternatives as set frontiers, not producer witness/edge selection.
        root_incoming=False
        for a in links:
            e.state();values=set()
            for p in s.roles:
                vs=e.read(a,p);e.state(len(vs));values.update(vs)
                if len(values)>budget.max_values:raise _Stop('base_endpoint_limit')
            for t in s.terminals:
                active,_=e.guard(a,t)
                if not active:continue
                front={a}
                for p in t.path:
                    nxt=set();e.charge(len(front)*(1+len(front).bit_length()))
                    for u in sorted(front):
                        vs=e.read(u,p);e.state(len(vs));nxt.update(vs)
                        if len(nxt)>budget.max_values:raise _Stop('terminal_frontier_limit')
                    front=nxt
                    if not front:break
                e.state(len(front));values.update(front)
                if len(values)>budget.max_values:raise _Stop('base_endpoint_limit')
            e.charge(len(values))
            if not values<=links.keys():raise _Refuse('missing_reachable_base_successor')
            root_incoming|=q in values
        if root_incoming!=(result.root_cycle is not None):raise _Refuse('nonempty_root_cycle_mismatch')
        expected=set(links)-{q}
        if root_incoming:expected.add(q)
        direct=e.read(q,query.predicate);observed=set(direct);previous=None;seen=set()
        for v in result.values:
            e.state()
            if type(v) is not TransitiveValue or type(v.object) is not str or type(v.status) is not str or v.object not in expected or previous is not None and v.object<=previous or type(v.rank_bound) is not int:raise _Refuse('invalid_transitive_output')
            previous=v.object;seen.add(v.object)
            l=result.root_cycle if v.object==q else links[v.object]
            if v.rank_bound!=l.rank_bound or v.status!=('observed' if v.object in observed else 'conditional_law'):raise _Refuse('output_status_or_rank_mismatch')
            if v.object in observed and (l.parent!=q or l.edge.law is not None or l.edge.role!=query.predicate):raise _Refuse('root_observed_receipt_not_preserved')
        e.charge(len(expected)+len(e.missing)*(1+len(e.missing).bit_length()))
        if expected!=seen or tuple(sorted(e.missing))!=result.missing_guards:raise _Refuse('incomplete_output_or_missing_guard')
        st='unknown' if not seen else 'fact' if seen<=observed else 'conditional_derived'
        if st!=result.status:raise _Refuse('status_mismatch')
        return TransitiveSCCVerification(True,'current_rooted_nonempty_base_reachability_and_transitive_copy_theorem',e.engine.work)
    except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return TransitiveSCCVerification(False,str(ex),e.engine.work)


def certified_transitive_scc_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded total work required')
    r=transitive_scc_read(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return TransitiveSCCCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_transitive_scc(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    return TransitiveSCCCertified(r.status if v.ok else 'hypothesis',v.reason,r if v.ok else None,r.work,v.work,r.work+v.work,v.ok)

@dataclass(frozen=True)
class ExpandedTransitiveWitness:
    target:str
    nodes:tuple[RankedNode,...]
    work:int
    complete:bool
    reason:str
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

class _Expansion:
    def __init__(self,cap,budget):self.cap=cap;self.b=budget;self.work=0;self.nodes=[]
    def charge(self,n=1):
        if self.work+n>self.cap:raise _Stop('witness_work_limit')
        self.work+=n
    def node(self,claim,kind,receipts=(),law=None,children=(),guard=None):
        self.charge(1+len(receipts)+len(children)+int(guard is not None))
        rank=0 if kind=='observed' else 1+max([self.nodes[i].rank for i in children]+([self.nodes[guard].rank] if guard is not None else []))
        if rank>self.b.max_rank or len(self.nodes)>=self.b.max_values:raise _Stop('witness_rank_or_node_limit')
        n=RankedNode(len(self.nodes),claim,rank,kind,receipts,law,children,guard);self.nodes.append(n);return n.id


def expand_transitive_witness(result,target,*,total_work_units,budget=RecursiveBudget()):
    """Expand a compact witness to a balanced ordered finite Law DAG.

    Structural convenience only; no current authority without the separate
    actual witness/current closure verifier. Balanced composition keeps rank
    at most the independently certified logarithmic bound.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded witness work required')
    e=_Expansion(total_work_units,budget)
    try:
        e.charge()
        if type(result) is not TransitiveSCCResult or result.complete is not True or type(target) is not str or type(result.shape) is not TransitiveSCCShape or type(result.tree) is not tuple or type(result.values) is not tuple or len(result.tree)+len(result.values)+int(result.root_cycle is not None)>budget.max_values or type(result.query) is not Query:raise _Refuse('invalid_compact_witness')
        s=result.shape;_shape_guard(s,budget,e.charge);rep=s.representative;q=result.query.subject;e.charge(len(result.values)+len(result.tree))
        if not all(type(x) is TransitiveLink and type(x.entity) is str and (x.parent is None or type(x.parent) is str) for x in result.tree) or not all(type(x) is TransitiveValue and type(x.object) is str and type(x.rank_bound) is int and type(x.status) is str for x in result.values):raise _Refuse('invalid_compact_links')
        v=next((x for x in result.values if x.object==target),None)
        if v is None:raise _Refuse('target_unavailable')
        links={l.entity:l for l in result.tree};edges=[];a=target
        if target==q:
            c=result.root_cycle
            if type(c) is not RootCycle or type(c.parent) is not str:raise _Refuse('no_nonempty_root_witness')
            edges.append((c.parent,q,c.edge));a=c.parent
        seen=set()
        while a!=q:
            e.charge();l=links[a]
            if a in seen or l.parent is None or l.edge is None or len(edges)>=budget.max_values:raise _Refuse('unrooted_or_unbounded_witness')
            seen.add(a);edges.append((l.parent,a,l.edge));a=l.parent
        if not edges:raise _Refuse('empty_path_not_evidence')
        edges.reverse();cp={c.key:c for c in s.copies};term={t.key:t for t in s.terminals};binary=next(c for c in s.concatenations if c.key==s.binary_law);to=dict(s.to_representative);fr=dict(s.from_representative)
        def obs(h):return e.node(Claim(h.subject,h.predicate,h.object),'observed',receipts=h.receipts)
        def convert(i,path):
            for k in path:
                c=cp[k];n=e.nodes[i];e.charge()
                if n.claim.predicate!=c.body:raise _Refuse('copy_path_mismatch')
                i=e.node(Claim(n.claim.subject,c.head,n.claim.object),'conditional_law',law=c.key,children=(i,))
            return i
        def base(a,b,w):
            _edge_shape(w,budget,e.charge)
            if w.law is None:
                if len(w.hops)!=1:raise _Refuse('observed_edge_shape')
                i=obs(w.hops[0])
            else:
                t=term[w.law];children=tuple(obs(h) for h in w.hops);guard=obs(w.guard) if w.guard else None
                i=e.node(Claim(a,t.head,b),'conditional_law',law=t.key,children=children,guard=guard)
            return convert(i,to[w.role])
        def balanced(lo,hi):
            e.charge()
            if hi-lo==1:return base(*edges[lo])
            mid=(lo+hi)//2;i=convert(balanced(lo,mid),fr[binary.path[0]]);j=convert(balanced(mid,hi),fr[binary.path[1]])
            first,last=e.nodes[i].claim,e.nodes[j].claim
            if first.object!=last.subject:raise _Refuse('binary_composition_chain')
            k=e.node(Claim(first.subject,binary.head,last.object),'conditional_law',law=binary.key,children=(i,j));return convert(k,to[binary.head])
        i=balanced(0,len(edges));n=e.nodes[i]
        if i!=len(e.nodes)-1 or n.claim!=Claim(q,rep,target) or n.rank>v.rank_bound or (n.kind=='observed')!=(v.status=='observed'):raise _Refuse('expanded_root_claim_or_rank')
        return ExpandedTransitiveWitness(target,tuple(e.nodes),e.work,True,'balanced_ordered_current_witness_structure_only')
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError,StopIteration) as ex:return ExpandedTransitiveWitness(target,(),e.work,False,str(ex))


def verify_expanded_transitive_witness(binding,world,laws,result,expanded,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent actual current source/rule/rank replay of one expanded
    witness (witness only, not completeness of entire compact result)."""
    e=_Transitive(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not TransitiveSCCResult or result.complete is not True or result.pin!=pin or result.query!=query or type(expanded) is not ExpandedTransitiveWitness or expanded.complete is not True or expanded.execution_permitted is not False or expanded.write_permitted is not False or expanded.hkb_support_qualified is not False or type(expanded.nodes) is not tuple or not 1<=len(expanded.nodes)<=budget.max_values:raise _Refuse('invalid_current_witness')
        if type(result.values) is not tuple or len(result.values)>budget.max_values or type(expanded.target) is not str:raise _Refuse('invalid_current_witness_target')
        _shape_guard(result.shape,budget,e.charge);e.preflight()
        if e.shape!=result.shape:raise _Refuse('shape_mismatch')
        e.charge(len(result.values));v=next((x for x in result.values if x.object==expanded.target),None)
        if v is None:raise _Refuse('target_unavailable')
        reached=set()
        for i,n in enumerate(expanded.nodes):
            if type(n) is not RankedNode or type(n.id) is not int or n.id!=i or type(n.rank) is not int or not 0<=n.rank<=budget.max_rank or type(n.claim) is not Claim or type(n.children) is not tuple or type(n.receipts) is not tuple:raise _Refuse('invalid_ranked_node')
            e.state(1+len(n.children)+len(n.receipts));c=n.claim
            if not all(type(x) is str for x in (c.subject,c.predicate,c.object,n.kind)) or n.law is not None and type(n.law) is not str or len(n.children)>4:raise _Refuse('invalid_ranked_node_fields')
            if n.kind=='observed':
                _receipts_shape(n.receipts,budget,e.charge)
                if n.rank!=0 or n.law is not None or n.children or n.guard is not None or not n.receipts or e.read(c.subject,c.predicate).get(c.object)!=n.receipts:raise _Refuse('current_observation_receipt_mismatch')
            elif n.kind=='conditional_law':
                law=e.actual_laws.get(n.law)
                if law is None or law.head!=c.predicate or n.receipts or len(n.children)!=len(law.path):raise _Refuse('current_declared_law_mismatch')
                e.world.check(law,c.subject);a=c.subject;ranks=[]
                for p,j in zip(law.path,n.children):
                    if type(j) is not int or not 0<=j<i:raise _Refuse('invalid_ordered_child')
                    k=expanded.nodes[j]
                    if k.claim.subject!=a or k.claim.predicate!=p:raise _Refuse('ordered_child_type_mismatch')
                    a=k.claim.object;ranks.append(k.rank)
                if a!=c.object:raise _Refuse('endpoint_mismatch')
                if law.guard:
                    j=n.guard
                    if type(j) is not int or not 0<=j<i:raise _Refuse('invalid_guard_child')
                    g=expanded.nodes[j]
                    if g.kind!='observed' or g.claim!=Claim(c.subject,*law.guard):raise _Refuse('guard_receipt_mismatch')
                    ranks.append(g.rank)
                elif n.guard is not None:raise _Refuse('unexpected_guard')
                if n.rank!=1+max(ranks):raise _Refuse('exact_rank_mismatch')
            else:raise _Refuse('invalid_node_kind')
        # No extraneous disconnected nodes in this one target witness.
        todo=[len(expanded.nodes)-1]
        while todo:
            j=todo.pop();e.charge()
            if j in reached:continue
            reached.add(j);n=expanded.nodes[j];e.charge(len(n.children)+int(n.guard is not None));todo.extend(n.children)
            if n.guard is not None:todo.append(n.guard)
        root=expanded.nodes[-1]
        if len(reached)!=len(expanded.nodes) or root.claim!=Claim(query.subject,query.predicate,expanded.target) or root.rank>v.rank_bound or (root.kind=='observed')!=(v.status=='observed'):raise _Refuse('expanded_root_claim_or_rank_mismatch')
        return TransitiveSCCVerification(True,'independent_current_ordered_witness_only',e.engine.work)
    except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return TransitiveSCCVerification(False,str(ex),e.engine.work)
