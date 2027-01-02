"""Exact narrow mutual-recursive transitive specialization (detached GOA).

Accepted complete grammar, with distinct homogeneous nonfunctional roles:
  h <- m; m <- h,e (left) OR m <- e,h (right); optional h <- e.
All actual observations of h, m, e remain evidence. Any additional relevant
law, guard, intensional edge, type mismatch or functional role refuses this
specialization. The general recursive operator is a separate fallback.
"""
from collections import deque
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .recursive_reasoning import RecursiveBudget,_Engine,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Query,Receipt,MAX_WORK
from .extraction import _edge

@dataclass(frozen=True)
class LinearShape:
    head:str
    mutual:str
    edge:str
    orientation:str
    fold_law:str
    advance_law:str
    seed_law:str|None

@dataclass(frozen=True)
class TreeLink:
    entity:str
    parent:str|None
    depth:int
    rank:int
    edge_receipts:tuple[Receipt,...]=()
    seed_kind:str|None=None
    seed_receipts:tuple[Receipt,...]=()

@dataclass(frozen=True)
class LinearValue:
    object:str
    status:str
    terminal:str
    seed_kind:str|None
    seed_receipts:tuple[Receipt,...]
    rank:int

@dataclass(frozen=True)
class LinearResult:
    status:str
    reason:str
    query:Query
    pin:object
    shape:LinearShape|None
    tree:tuple[TreeLink,...]
    values:tuple[LinearValue,...]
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
class LinearVerification:
    ok:bool
    reason:str
    work:int

@dataclass(frozen=True)
class LinearCertified:
    status:str
    reason:str
    result:LinearResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

class _Ineligible(Exception):pass

class _Linear:
    def __init__(self,binding,world,pin,query,laws,budget,catalog_budget):
        self.engine=_Engine(binding,world,pin,query,laws,budget,'delta',catalog_budget)
        self.world,self.pin,self.query,self.b=world,pin,query,budget
        self.shape=None;self.slots={};self.rows=self.states=0;self.tree={};self.out={}
    def charge(self,n=1):self.engine.charge(n)
    def state(self,n=1):
        self.charge(n)
        if n>self.b.max_states-self.states:raise _Stop('state_limit')
        self.states+=n
    def preflight(self):
        self.engine.preflight();by=self.engine.byhead;h=self.query.predicate;hl=tuple(by[h]);self.charge(1+len(hl))
        if len(hl) not in (1,2) or any(l.guard or len(l.path)!=1 for l in hl):raise _Ineligible('head_grammar')
        matches=[]
        for fold in hl:
            self.charge();m=fold.path[0];ml=tuple(by[m])
            if m==h or len(ml)!=1 or ml[0].guard or len(ml[0].path)!=2:continue
            adv=ml[0];a,b=adv.path
            if a==h and b not in (h,m):e=b;ori='left'
            elif b==h and a not in (h,m):e=a;ori='right'
            else:continue
            if by[e]:continue
            extra=tuple(l for l in hl if l!=fold)
            if extra and extra[0].path!=(e,):continue
            self.charge(len(self.engine.selected))
            if set(self.engine.selected)!={fold.key,adv.key,*[l.key for l in extra]}:continue
            rs=[self.engine.role(p) for p in (h,m,e)];self.charge(3)
            if any(r.functional or r.domain!=r.target or r.domain!=rs[0].domain for r in rs):continue
            matches.append(LinearShape(h,m,e,ori,fold.key,adv.key,extra[0].key if extra else None))
        if len(matches)!=1:raise _Ineligible('not_exact_linear_mutual_SCC')
        self.shape=matches[0]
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
        self.rows+=len(rows);self.charge(len(group));result={v:tuple(rs) for v,rs in group.items()};self.slots[key]=result;return result
    def seeds(self,a):
        s=self.shape;out={}
        for kind,p in (('observed_head',s.head),('observed_mutual',s.mutual),('edge_seed',s.edge)):
            if kind=='edge_seed' and s.seed_law is None:continue
            for v,rs in self.read(a,p).items():self.state();out.setdefault(v,(kind,rs))
        return out
    def add_link(self,link):
        self.state(1+len(link.edge_receipts)+len(link.seed_receipts))
        if len(self.tree)+len(self.out)>=self.b.max_values or link.rank>self.b.max_rank:raise _Stop('tree_or_rank_limit')
        self.tree[link.entity]=link
    def add_value(self,value):
        self.state(1+len(value.seed_receipts))
        if len(self.tree)+len(self.out)>=self.b.max_values or value.rank>self.b.max_rank:raise _Stop('value_or_rank_limit')
        self.out[value.object]=value
    def left(self):
        q=self.query.subject;s=self.shape;todo=deque()
        for v,(k,rs) in self.seeds(q).items():
            rank=0 if k=='observed_head' else 1
            self.add_link(TreeLink(v,None,0,rank,seed_kind=k,seed_receipts=rs));todo.append(v)
        while todo:
            a=todo.popleft();self.state();parent=self.tree[a]
            for v,rs in self.read(a,s.edge).items():
                self.state()
                if v not in self.tree:
                    self.add_link(TreeLink(v,a,parent.depth+1,parent.rank+2,edge_receipts=rs));todo.append(v)
        for v,l in self.tree.items():self.add_value(LinearValue(v,'observed' if l.seed_kind=='observed_head' else 'conditional_law',v,None,(),l.rank))
    def right(self):
        q=self.query.subject;s=self.shape;todo=deque([q]);self.add_link(TreeLink(q,None,0,0))
        while todo:
            a=todo.popleft();self.state();parent=self.tree[a]
            for v,(k,rs) in self.seeds(a).items():
                self.state()
                if v not in self.out:
                    rank=2*parent.depth+(0 if k=='observed_head' else 1)
                    self.add_value(LinearValue(v,'observed' if a==q and k=='observed_head' else 'conditional_law',a,k,rs,rank))
            for v,rs in self.read(a,s.edge).items():
                self.state()
                if v not in self.tree:
                    self.add_link(TreeLink(v,a,parent.depth+1,2*(parent.depth+1),edge_receipts=rs));todo.append(v)
    def run(self):
        result=();tree=();complete=False
        try:
            self.preflight();(self.left if self.shape.orientation=='left' else self.right)()
            self.charge(len(self.out)*(1+len(self.out).bit_length())+len(self.tree));result=tuple(self.out[v] for v in sorted(self.out));tree=tuple(self.tree.values());complete=True
            status='unknown' if not result else 'fact' if all(v.status=='observed' for v in result) else 'conditional_derived';reason='exact_linear_mutual_reachability'
        except _Ineligible as e:status='ineligible';reason=str(e)
        except _Stop as e:status='hypothesis';reason=str(e)
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';reason=str(e)
        return LinearResult(status,reason,self.query,self.pin,self.shape,tree,result,self.engine.work,self.rows,len(self.slots),self.states,complete)

def linear_recursive(binding,world,pin,query:Query,laws:tuple,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    return _Linear(binding,world,pin,query,laws,budget,catalog_budget).run()

def verify_linear(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent rooted-forest soundness and closed reachability check.

    No iterative relation closure or witness expansion. Tree ranks prove every
    parent chain finite and rooted in actual evidence; all outgoing edge slots
    of every reached vertex are independently checked for completeness.
    """
    e=_Linear(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if (type(result) is not LinearResult or result.pin!=pin or result.query!=query or not result.complete or result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived','unknown')):raise _Refuse('invalid_result')
        if len(result.tree)+len(result.values)>budget.max_values:raise _Stop('value_limit')
        e.preflight();s=e.shape;q=query.subject
        if s!=result.shape:raise _Refuse('shape_mismatch')
        # Independent semantic seed slots. Include all corroborating sources.
        def seedset(a):
            out={}
            for k,p in (('observed_head',s.head),('observed_mutual',s.mutual),('edge_seed',s.edge)):
                if k=='edge_seed' and s.seed_law is None:continue
                for v,rs in e.read(a,p).items():e.state();out.setdefault(v,(k,rs))
            return out
        roots=seedset(q) if s.orientation=='left' else None;links={}
        for l in result.tree:
            if type(l) is not TreeLink:raise _Refuse('link_type')
            e.state(1+len(l.edge_receipts)+len(l.seed_receipts))
            if l.entity in links or type(l.rank) is not int or type(l.depth) is not int or not 0<=l.rank<=budget.max_rank or l.depth<0:raise _Refuse('duplicate_or_invalid_rank')
            if l.parent is None:
                if l.depth or l.edge_receipts:raise _Refuse('root_shape')
                if s.orientation=='right':
                    if l.entity!=q or l.rank or l.seed_kind is not None or l.seed_receipts:raise _Refuse('wrong_right_root')
                else:
                    actual=roots.get(l.entity)
                    if actual is None or actual!=(l.seed_kind,l.seed_receipts) or l.rank!=(0 if l.seed_kind=='observed_head' else 1):raise _Refuse('wrong_left_seed')
            else:
                parent=links.get(l.parent)
                if parent is None or l.depth!=parent.depth+1 or l.rank!=parent.rank+2 or l.seed_kind is not None or l.seed_receipts:raise _Refuse('invalid_parent_rank')
                if not l.edge_receipts or e.read(l.parent,s.edge).get(l.entity)!=l.edge_receipts:raise _Refuse('edge_receipt_mismatch')
                if roots is not None and l.entity in roots:raise _Refuse('observed_seed_not_preserved')
            links[l.entity]=l
        if roots is not None:
            e.charge(len(roots));
            if not set(roots)<=links.keys():raise _Refuse('missing_seed')
        elif q not in links:raise _Refuse('missing_right_root')
        # Closed reachability: every edge successor must occur in tree;
        # rooted rank induction gives reverse inclusion, hence exact closure.
        all_values=set();seed_cache={}
        for a in links:
            e.state()
            for v in e.read(a,s.edge):
                e.state()
                if v not in links:raise _Refuse('missing_edge_successor')
            if s.orientation=='right':
                ss=seedset(a);seed_cache[a]=ss;e.charge(len(ss));all_values.update(ss)
        if s.orientation=='left':e.charge(len(links));all_values=set(links)
        direct=e.read(q,s.head);seen=set();previous=None
        for v in result.values:
            if type(v) is not LinearValue:raise _Refuse('value_type')
            e.state(1+len(v.seed_receipts))
            if v.object in seen or (previous is not None and v.object<=previous) or v.terminal not in links or type(v.rank) is not int or not 0<=v.rank<=budget.max_rank:raise _Refuse('invalid_output')
            seen.add(v.object);previous=v.object;link=links[v.terminal]
            status='observed' if v.object in direct else 'conditional_law'
            if v.status!=status:raise _Refuse('observed_status_mismatch')
            if s.orientation=='left':
                if v.object!=v.terminal or v.seed_kind is not None or v.seed_receipts or v.rank!=link.rank:raise _Refuse('left_output_witness')
            else:
                actual=seed_cache[v.terminal].get(v.object)
                if actual is None or actual!=(v.seed_kind,v.seed_receipts) or v.rank!=2*link.depth+(0 if v.seed_kind=='observed_head' else 1):raise _Refuse('right_seed_witness')
                if status=='observed' and (v.terminal!=q or v.seed_kind!='observed_head'):raise _Refuse('root_observation_not_preserved')
        e.charge(len(all_values));
        if seen!=all_values:raise _Refuse('output_not_exact')
        expected='unknown' if not seen else 'fact' if seen<=direct.keys() else 'conditional_derived'
        if result.status!=expected:raise _Refuse('status_mismatch')
        return LinearVerification(True,'ranked_rooted_forest_and_closed_current_edges',e.engine.work)
    except (_Stop,_Refuse,_Ineligible,ValueError,TypeError,KeyError,AttributeError) as ex:return LinearVerification(False,str(ex),e.engine.work)

def certified_linear_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=linear_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return LinearCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_linear(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return LinearCertified('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return LinearCertified(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)

@dataclass(frozen=True)
class LinearWitnessStep:
    subject:str
    predicate:str
    object:str
    rank:int
    kind:str
    law:str|None=None
    receipts:tuple[Receipt,...]=()
    children:tuple[int,...]=()

def expand_linear_witness(result:LinearResult,object:str,*,max_steps=4096):
    """Bounded diagnostic expansion of one compressed witness DAG.

    Call only after current `verify_linear` succeeds. Not a verification API.
    Expands observed seed and edge receipts plus explicit fold/advance law
    applications, preserving ordered body children and actual witness ranks.
    """
    if type(max_steps) is not int or not 0<=max_steps<=16384 or not result.complete:raise ValueError('invalid expansion limit/result')
    # Separate fixed lookup-array cap bounds indexing work independently
    # of the caller-provided explicit expansion step cap.
    if len(result.tree)+len(result.values)>16384:raise ValueError('lookup hard cap')
    s=result.shape;q=result.query.subject;tree={l.entity:l for l in result.tree};val=next((v for v in result.values if v.object==object),None)
    if val is None:raise ValueError('unknown output')
    route=[];a=val.terminal;seen=set()
    while True:
        if a in seen or len(route)>=max_steps:raise ValueError('cyclic or over-budget route')
        seen.add(a);l=tree[a];route.append(l)
        if l.parent is None:break
        a=l.parent
    out=[]
    def add(a,p,b,rank,kind,law=None,rs=(),children=()):
        if len(out)>=max_steps:raise ValueError('expansion step cap')
        i=len(out);out.append(LinearWitnessStep(a,p,b,rank,kind,law,rs,children));return i
    def seed(a,b,k,rs):
        if k=='observed_head':return add(a,s.head,b,0,'observed',rs=rs)
        p=s.mutual if k=='observed_mutual' else s.edge;law=s.fold_law if k=='observed_mutual' else s.seed_law
        i=add(a,p,b,0,'observed',rs=rs);return add(a,s.head,b,1,'conditional_law',law,children=(i,))
    if s.orientation=='left':
        root=route[-1];previous=seed(q,root.entity,root.seed_kind,root.seed_receipts)
        for l in reversed(route[:-1]):
            edge=add(l.parent,s.edge,l.entity,0,'observed',rs=l.edge_receipts)
            n=add(q,s.mutual,l.entity,out[previous].rank+1,'conditional_law',s.advance_law,children=(previous,edge))
            previous=add(q,s.head,l.entity,out[n].rank+1,'conditional_law',s.fold_law,children=(n,))
    else:
        previous=seed(val.terminal,object,val.seed_kind,val.seed_receipts)
        for l in route[:-1]:
            edge=add(l.parent,s.edge,l.entity,0,'observed',rs=l.edge_receipts)
            n=add(l.parent,s.mutual,object,out[previous].rank+1,'conditional_law',s.advance_law,children=(edge,previous))
            previous=add(l.parent,s.head,object,out[n].rank+1,'conditional_law',s.fold_law,children=(n,))
    assert out[previous].rank==val.rank and (out[previous].subject,out[previous].predicate,out[previous].object)==(q,s.head,object)
    return tuple(out)
