"""Bounded positive, query-demand recursive GOA over explicit HKB laws.

Least fixed point of observed facts and guarded, set-valued intensional rules.
No recursive fact is written or promoted to verified HKB support. Missing
observed guards do not activate rules; unknown is not negation. Caller owns
completeness of the declared catalog; exact pin is independently recomputed.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .nested_reasoning import Claim
from .proofs import Query,Receipt,MAX_WORK
from .extraction import _edge
from .law_catalog import CatalogBudget,CatalogPin,issue_law_catalog
from .hkb_direct import HKBReadBinding,_binding_current

@dataclass(frozen=True)
class RecursiveBudget:
    max_work_units:int=100000
    max_demands:int=2048
    max_rows:int=4096
    max_values:int=8192
    max_states:int=32768
    max_rank:int=512
    max_laws:int=32
    max_rounds:int=1024
    def __post_init__(self):
        if any(type(x) is not int or x<0 for x in vars(self).values()):raise ValueError('invalid caps')
        if self.max_work_units>MAX_WORK or self.max_laws>32 or self.max_demands>4096 or self.max_rows>16384 or self.max_values>32768 or self.max_states>131072 or self.max_rank>4096 or self.max_rounds>8192:raise ValueError('hard cap')

@dataclass(frozen=True)
class RankedNode:
    id:int
    claim:Claim
    rank:int
    kind:str
    receipts:tuple[Receipt,...]=()
    law:str|None=None
    children:tuple[int,...]=()
    guard:int|None=None

@dataclass(frozen=True)
class RecursiveResult:
    status:str
    reason:str
    query:Query
    pin:object
    selected_laws:tuple[str,...]
    recursive_roles:tuple[str,...]
    values:tuple[tuple[str,int],...]
    nodes:tuple[RankedNode,...]
    missing_guards:tuple[tuple[str,str],...]
    demand_keys:tuple[tuple[str,str],...]
    work:int
    catalog_work:int
    rows:int
    demands:int
    states:int
    rounds:int
    complete:bool
    method:str
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def certificate(self):
        return sha256(json.dumps(asdict(self),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

class _Stop(Exception):pass
class _Refuse(Exception):pass

def _actual_local_types(world):
    """The actual pinned Map's canonical dataclass classes, not subclasses.

    Call only after existing actual HKB binding/Map qualification (or inside
    a private same-current helper of that qualification). This is a local
    data shape guard, not authentication of hostile Python runtime or the
    absence of a displaced/omitted noncanonical index row elsewhere.
    """
    gl=type(world).lookup.__globals__
    role,fact=gl.get('Role'),gl.get('Fact')
    if gl.get('Map') is not type(world) or not isinstance(role,type) or not isinstance(fact,type):raise _Refuse('actual_hkb_local_types_unavailable')
    return role,fact


def _canonical_local_role(world,predicate,role_type):
    role=world.schema.get(predicate)
    if role is not None and type(role) is not role_type:raise _Refuse('noncanonical_actual_role_type')
    if role is not None and role.name!=predicate:raise _Refuse('actual_role_key_mismatch')
    return role


def _require_local_fact(row,fact_type):
    # Already-paid actual row validation. Before any row attribute access:
    # Fact subclasses may override source/subject/role despite the same
    # vars()-based upstream Map version. A locally absent displaced row is
    # not discoverable from a bounded lookup; trusted Map admission required.
    if type(row) is not fact_type:raise _Refuse('noncanonical_actual_fact_type')


class _Engine:
    def __init__(self,binding,world,pin,query,laws,budget,method,catalog_budget):
        self.binding,self.world,self.pin,self.q,self.laws,self.b,self.method= binding,world,pin,query,laws,budget,method
        self.cb=catalog_budget;self.work=self.catalog_work=self.rows=self.states=self.rounds=0
        self.role_type=self.fact_type=None
        self.byhead=defaultdict(list);self.selected=[];self.cycles=();self.nodes=[];self.table={};self.observed={};self.missing=set();self.active={};self.agenda=deque();self.subs=defaultdict(list);self.seen=set();self.dirty=deque();self.dirty_set=set();self.dirty_deps=defaultdict(dict)
    def charge(self,n=1):
        if self.work+n>self.b.max_work_units:raise _Stop('work_limit')
        self.work+=n
    def role(self,predicate):
        return _canonical_local_role(self.world,predicate,self.role_type)
    def require_fact(self,row):
        _require_local_fact(row,self.fact_type)
    def preflight(self):
        if type(self.binding) is not HKBReadBinding or not _binding_current(self.binding) or type(self.world) is not self.binding.map_type:raise _Refuse('actual_pinned_HKB_required')
        self.role_type,self.fact_type=_actual_local_types(self.world)
        if type(self.pin) is not CatalogPin or self.world.version!=self.pin.generation or self.world.scope_versions.get(self.pin.context,'')!=self.pin.scope_version:raise _Refuse('stale_snapshot')
        if type(self.laws) is not tuple or len(self.laws)>self.cb.max_catalog_laws:raise _Stop('catalog_limit')
        cap=min(self.cb.max_work_units,self.b.max_work_units-self.work)
        issue=issue_law_catalog(self.binding,self.world,self.laws,self.pin,replace(self.cb,max_work_units=cap),indexed=False)
        self.charge(issue.work_units);self.catalog_work=issue.work_units
        if issue.status=='deferred':raise _Stop(issue.reason)
        if issue.status!='issued':raise _Refuse(issue.reason)
        index=defaultdict(list);keys=set()
        for law in self.laws:
            self.charge(1)
            if law.key in keys:raise _Refuse('duplicate_law')
            keys.add(law.key);index[law.head].append(law)
        pending=deque([self.q.predicate]);seen={self.q.predicate};deps={}
        r=self.role(self.q.predicate)
        if r is None or self.world.entities.get(self.q.subject)!=r.domain:raise _Refuse('ill_typed_query')
        while pending:
            h=pending.popleft();self.charge();deps[h]=set()
            self.charge(len(index[h])*(1+len(index[h]).bit_length()))
            for law in sorted(index[h],key=lambda l:l.key):
                self.charge(3+len(law.path)+len(law.fit_versions)+len(law.sources));self.selected.append(law.key)
                if len(self.selected)>min(self.b.max_laws,self.cb.max_selected_laws):raise _Stop('law_limit')
                head=self.role(h)
                if head is None or head.functional:raise _Refuse('functional_derived_role_unqualified')
                kind=head.domain
                if law.guard:
                    g=self.role(law.guard[0]);self.charge()
                    if g is None or not g.functional or g.domain!=kind or self.world.entities.get(law.guard[1])!=g.target:raise _Refuse('ill_typed_guard')
                for p in law.path:
                    role=self.role(p)
                    if role is None or role.domain!=kind:raise _Refuse('ill_typed_path')
                    kind=role.target;deps[h].add(p)
                    if p not in seen:
                        if len(seen)>=self.cb.max_dependency_roles:raise _Stop('dependency_role_limit')
                        seen.add(p);pending.append(p)
                if kind!=head.target:raise _Refuse('ill_typed_head')
                if any(self.world.scope_versions.get(s)!=v for s,v in law.fit_versions):raise _Refuse('stale_law')
                self.byhead[h].append(law)
        # Bounded SCC membership via reachability; every reached role counted.
        cycles=[]
        self.charge(len(deps)*(1+len(deps).bit_length()))
        for h in sorted(deps):
            if not deps[h]:continue
            self.charge(len(deps[h])*(1+len(deps[h]).bit_length()));stack=list(sorted(deps[h]));visited=set()
            while stack:
                self.charge();p=stack.pop()
                if p==h:cycles.append(h);break
                if p not in visited:
                    visited.add(p);self.charge(len(deps[p])*(1+len(deps[p]).bit_length()));stack.extend(sorted(deps[p]-visited))
        self.cycles=tuple(cycles)
    def obs(self,key):
        self.charge()
        if key in self.observed:return self.observed[key]
        if len(self.observed)>=self.b.max_demands:raise _Stop('slot_limit')
        a,p=key;r=self.role(p)
        if self.world.entities.get(a)!=r.domain:raise _Refuse('ill_typed_subject')
        rows=self.world.lookup(self.pin.context,a,p);self.charge()
        if type(rows) is not tuple:raise _Refuse('invalid_lookup')
        if len(rows)>self.b.max_rows-self.rows:raise _Stop('row_limit')
        self.charge(len(rows));group=defaultdict(list)
        for row in rows:
            self.require_fact(row)
            e=_edge(self.world,row,a,p,self.pin.context,self.pin.scope_version,r)
            group[e.object].append(Receipt(e.id,e.source,e.version,e.scope_version))
        self.rows+=len(rows)
        if r.functional and len(group)>1:raise _Refuse('observed_functional_conflict')
        out={}
        for v,rs in group.items():out[v]=self.node(Claim(a,p,v),'observed',0,tuple(rs))
        self.observed[key]=out;return out
    def node(self,claim,kind,rank,receipts=(),law=None,children=(),guard=None):
        if rank>self.b.max_rank or len(self.nodes)>=self.b.max_values:raise _Stop('rank_or_value_limit')
        self.charge(1+len(receipts)+len(children)+int(guard is not None))
        i=len(self.nodes);self.nodes.append(RankedNode(i,claim,rank,kind,receipts,law,children,guard));return i
    def insert(self,key,v,law,children,guard):
        self.charge();vs=self.table[key]
        if v in vs:return False
        rank=1+max([self.nodes[i].rank for i in children]+([self.nodes[guard].rank] if guard is not None else []))
        i=self.node(Claim(*key,v),'conditional_law',rank,law=law.key,children=children,guard=guard);vs[v]=i
        if self.method=='delta':
            n=len(self.subs[key]);self.charge()
            if n:self.agenda.append(('value',key,v,i,n))
        elif self.method=='dirty_scan':
            for parent in self.dirty_deps[key]:self.mark_dirty(parent)
        return True
    def demand(self,key):
        self.charge()
        if key in self.table:return
        if len(self.table)>=self.b.max_demands:raise _Stop('demand_limit')
        self.table[key]=dict(self.obs(key));rules=[]
        for law in self.byhead[key[1]]:
            self.charge(1+len(law.path)+int(law.guard is not None));self.world.check(law,key[0]);g=None
            if law.guard:
                gp,gv=law.guard;values=self.obs((key[0],gp))
                if not values:self.missing.add((key[0],gp))
                if gv not in values:continue
                g=values[gv]
            rules.append((law,g))
            if self.method=='delta':self.state(key,law,g,0,key[0],())
        self.active[key]=tuple(rules)
        if self.method=='dirty_scan':self.mark_dirty(key)
    def state(self,key,law,guard,pos,current,children):
        self.charge();sid=(key,law.key,pos,current)
        if sid in self.seen:return
        if self.states>=self.b.max_states:raise _Stop('state_limit')
        self.states+=1;self.seen.add(sid);self.agenda.append(('state',key,law,guard,pos,current,children))
    def delta(self):
        self.demand((self.q.subject,self.q.predicate))
        while self.agenda:
            self.charge();event=self.agenda.popleft()
            if event[0]=='value':
                _,sub,v,i,n=event
                for j in range(n):
                    key,law,g,pos,children=self.subs[sub][j];self.charge();self.state(key,law,g,pos+1,v,children+(i,))
                continue
            _,key,law,g,pos,current,children=event
            if pos==len(law.path):self.insert(key,current,law,children,g);continue
            sub=(current,law.path[pos]);self.demand(sub)
            self.charge();self.subs[sub].append((key,law,g,pos,children))
            for v,i in self.table[sub].items():self.charge();self.state(key,law,g,pos+1,v,children+(i,))
    def mark_dirty(self,key):
        self.charge()
        if key not in self.dirty_set:self.dirty_set.add(key);self.dirty.append(key)
    def scan_key(self,key):
        for law,g in self.active[key]:
            self.charge();front={key[0]:()}
            for p in law.path:
                nxt={}
                for a,path in front.items():
                    sub=(a,p);self.demand(sub)
                    if self.method=='dirty_scan':self.charge();self.dirty_deps[sub][key]=None
                    for v,i in self.table[sub].items():
                        self.charge()
                        if self.states>=self.b.max_states:raise _Stop('state_limit')
                        self.states+=1
                        if v not in nxt:nxt[v]=path+(i,)
                front=nxt
                if not front:break
            for v,path in front.items():self.insert(key,v,law,path,g)
    def scan(self):
        self.demand((self.q.subject,self.q.predicate))
        while True:
            if self.rounds>=self.b.max_rounds:raise _Stop('round_limit')
            self.rounds+=1;before=(len(self.table),len(self.nodes));self.charge(len(self.table))
            for key in tuple(self.table):self.scan_key(key)
            if before==(len(self.table),len(self.nodes)):return
    def dirty_scan(self):
        self.demand((self.q.subject,self.q.predicate))
        while self.dirty:
            if self.rounds>=self.b.max_rounds:raise _Stop('round_limit')
            self.rounds+=1;self.charge();key=self.dirty.popleft();self.dirty_set.remove(key);self.scan_key(key)
    def run(self):
        status='refused';reason='';values=();complete=False
        try:
            self.preflight();{'delta':self.delta,'scan':self.scan,'dirty_scan':self.dirty_scan}[self.method]();vs=self.table[self.q.subject,self.q.predicate]
            self.charge(len(vs)*(1+len(vs).bit_length())+len(self.missing)*(1+len(self.missing).bit_length())+len(self.table)*(1+len(self.table).bit_length()));values=tuple(sorted(vs.items()));complete=True
            status='unknown' if not values else 'fact' if all(self.nodes[i].rank==0 for _,i in values) else 'conditional_derived';reason='least_fixed_point_observed_guard_semantics'
        except _Stop as e:status='hypothesis';reason=str(e)
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';reason=str(e)
        # No partial qualified values or witness graph on cap/refusal.
        return RecursiveResult(status,reason,self.q,self.pin,tuple(self.selected),self.cycles,values,tuple(self.nodes) if complete else (),tuple(sorted(self.missing)),tuple(sorted(self.table)) if complete else (),self.work,self.catalog_work,self.rows,len(self.table),self.states,self.rounds,complete,self.method)

def recursive_reason(binding,world,pin,query:Query,laws:tuple,*,budget=RecursiveBudget(),method='delta',catalog_budget=CatalogBudget()):
    if method not in ('delta','scan','dirty_scan'):raise ValueError('unknown method')
    return _Engine(binding,world,pin,query,laws,budget,method,catalog_budget).run()

@dataclass(frozen=True)
class RecursiveVerification:
    ok:bool
    reason:str
    work:int
    completeness_checked:bool=False

def verify_recursive(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),completeness=True,completeness_mode='replay'):
    """Independent rank/receipt replay; optional opposite-method fixed point.

    Witness verification alone cannot certify omitted endpoints. No execution
    permission; caller must explicitly bind expected query and catalog pin.
    """
    if completeness_mode not in ('replay','closure'):raise ValueError('unknown completeness mode')
    e=_Engine(binding,world,pin,query,laws,budget,'scan',catalog_budget)
    try:
        if type(result) is not RecursiveResult or result.pin!=pin or result.query!=query or not result.complete or result.execution_permitted or result.write_permitted or result.status not in ('fact','conditional_derived','unknown'):raise _Refuse('invalid_result')
        if len(result.nodes)>budget.max_values or len(result.values)>budget.max_values:raise _Stop('value_limit')
        e.preflight()
        if tuple(e.selected)!=result.selected_laws or e.cycles!=result.recursive_roles:raise _Refuse('selection_mismatch')
        bylaw={law.key:law for ls in e.byhead.values() for law in ls};obs_cache={};seen=set();claims={}
        for i,n in enumerate(result.nodes):
            e.charge();c=n.claim
            if type(n) is not RankedNode or n.id!=i or type(n.rank) is not int or not 0<=n.rank<=budget.max_rank or c in seen:raise _Refuse('invalid_node_or_duplicate')
            seen.add(c);claims[c]=i
            role=e.role(c.predicate)
            if world.entities.get(c.subject)!=role.domain or world.entities.get(c.object)!=role.target:raise _Refuse('node_type')
            if n.kind=='observed':
                if n.rank!=0 or n.law is not None or n.children or n.guard is not None:raise _Refuse('observed_shape')
                key=(c.subject,c.predicate)
                if key not in obs_cache:
                    if len(obs_cache)>=budget.max_demands:raise _Stop('slot_limit')
                    e.charge();rows=world.lookup(pin.context,*key)
                    if type(rows) is not tuple:raise _Refuse('invalid_lookup')
                    if len(rows)>budget.max_rows-e.rows:raise _Stop('row_limit')
                    e.charge(len(rows));e.rows+=len(rows);group=defaultdict(list)
                    for row in rows:
                        e.require_fact(row)
                        ed=_edge(world,row,*key,pin.context,pin.scope_version,role)
                        group[ed.object].append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
                    if role.functional and len(group)>1:raise _Refuse('observed_conflict')
                    obs_cache[key]=group
                actual=tuple(obs_cache[key].get(c.object,()))
                if not actual or n.receipts!=actual:raise _Refuse('receipt_mismatch')
            elif n.kind=='conditional_law':
                law=bylaw.get(n.law)
                if law is None or law.head!=c.predicate or n.receipts or len(n.children)!=len(law.path):raise _Refuse('law_shape')
                e.charge(len(law.path)+1+int(law.guard is not None));world.check(law,c.subject);current=c.subject;ranks=[]
                for p,j in zip(law.path,n.children):
                    e.charge()
                    if type(j) is not int or not 0<=j<i:raise _Refuse('cyclic_witness')
                    child=result.nodes[j]
                    if child.claim.subject!=current or child.claim.predicate!=p:raise _Refuse('path_mismatch')
                    current=child.claim.object;ranks.append(child.rank)
                if current!=c.object:raise _Refuse('wrong_endpoint')
                if law.guard:
                    j=n.guard;e.charge()
                    if type(j) is not int or not 0<=j<i:raise _Refuse('guard_index')
                    g=result.nodes[j]
                    if g.kind!='observed' or g.claim!=Claim(c.subject,*law.guard):raise _Refuse('guard_mismatch')
                    ranks.append(g.rank)
                elif n.guard is not None:raise _Refuse('extra_guard')
                if n.rank!=1+max(ranks):raise _Refuse('rank_mismatch')
            else:raise _Refuse('node_kind')
        previous=None
        for v,i in result.values:
            e.charge()
            if type(i) is not int or not 0<=i<len(result.nodes) or result.nodes[i].claim!=Claim(query.subject,query.predicate,v) or (previous is not None and v<=previous):raise _Refuse('value_mismatch')
            previous=v
        expected='unknown' if not result.values else 'fact' if all(result.nodes[i].rank==0 for _,i in result.values) else 'conditional_derived'
        if expected!=result.status:raise _Refuse('status_mismatch')
        if completeness and completeness_mode=='closure':
            # Fixed-point sandwich: ranked witnesses establish soundness;
            # a single independent final-table closure check establishes
            # completeness. No repeated derivation or new HKB observation.
            if type(result.demand_keys) is not tuple or len(result.demand_keys)>budget.max_demands:raise _Stop('demand_limit')
            e.charge(len(result.demand_keys)*(1+len(result.demand_keys).bit_length()))
            if result.demand_keys!=tuple(sorted(set(result.demand_keys))):raise _Refuse('noncanonical_demands')
            demands=set(result.demand_keys);table=defaultdict(dict)
            for n in result.nodes:
                e.charge();c=n.claim;table[c.subject,c.predicate][c.object]=n
                if n.kind=='conditional_law' and (c.subject,c.predicate) not in demands:raise _Refuse('undemanded_derived_node')
            def observed(key):
                e.charge()
                if key in obs_cache:return obs_cache[key]
                if len(obs_cache)>=budget.max_demands:raise _Stop('slot_limit')
                a,p=key;role=e.role(p)
                if world.entities.get(a)!=role.domain:raise _Refuse('slot_type')
                rows=world.lookup(pin.context,a,p);e.charge()
                if type(rows) is not tuple or len(rows)>budget.max_rows-e.rows:raise _Stop('row_limit')
                e.charge(len(rows));e.rows+=len(rows);group=defaultdict(list)
                for row in rows:
                    e.require_fact(row)
                    ed=_edge(world,row,a,p,pin.context,pin.scope_version,role)
                    group[ed.object].append(Receipt(ed.id,ed.source,ed.version,ed.scope_version))
                if role.functional and len(group)>1:raise _Refuse('observed_conflict')
                obs_cache[key]=group;return group
            root=(query.subject,query.predicate);pending=deque([root]);seen_demand={root};missing=set();checked_slots=set()
            def check_observations(key):
                direct=observed(key);checked_slots.add(key)
                for v in direct:
                    e.charge();n=table[key].get(v)
                    if n is None or n.kind!='observed':raise _Refuse('omitted_current_observation')
                return direct
            while pending:
                key=pending.popleft();e.charge()
                if key not in demands:raise _Refuse('missing_required_demand')
                a,p=key;check_observations(key)
                for law in e.byhead[p]:
                    e.charge(1+len(law.path)+int(law.guard is not None));world.check(law,a)
                    if law.guard:
                        gp,gv=law.guard;g=check_observations((a,gp))
                        if not g:missing.add((a,gp))
                        if gv not in g:continue
                    frontier={a}
                    for pred in law.path:
                        nxt=set()
                        # Witness identities never influence set reachability.
                        e.charge(len(frontier)*(1+len(frontier).bit_length()))
                        for u in sorted(frontier):
                            sub=(u,pred);e.charge()
                            if sub not in demands:raise _Refuse('missing_body_demand')
                            if sub not in seen_demand:seen_demand.add(sub);pending.append(sub)
                            n=len(table[sub]);e.charge(n)
                            if n>budget.max_states-e.states:raise _Stop('closure_state_limit')
                            e.states+=n
                            nxt.update(table[sub])
                        frontier=nxt
                        if not frontier:break
                    for v in frontier:
                        e.charge()
                        if v not in table[key]:raise _Refuse('missing_derivable_value')
            if seen_demand!=demands:raise _Refuse('extraneous_demands')
            e.charge(len(result.nodes))
            if any((n.claim.subject,n.claim.predicate) not in checked_slots for n in result.nodes):raise _Refuse('extraneous_observation_slot')
            e.charge(len(missing)*(1+len(missing).bit_length())+len(table[root])*(1+len(table[root]).bit_length()))
            if tuple(sorted(missing))!=result.missing_guards:raise _Refuse('missing_guard_mismatch')
            if tuple(sorted((v,n.id) for v,n in table[root].items()))!=result.values:raise _Refuse('omitted_query_value')
        elif completeness:
            r=recursive_reason(binding,world,pin,query,laws,budget=replace(budget,max_work_units=budget.max_work_units-e.work),method='dirty_scan' if result.method=='delta' else 'delta',catalog_budget=catalog_budget)
            e.charge(r.work)
            if not r.complete:raise _Stop('independent_replay_incomplete')
            def semantics(x):return x.status,tuple((v,x.nodes[i].kind) for v,i in x.values),x.missing_guards,x.demand_keys
            if semantics(r)!=semantics(result):raise _Refuse('least_fixed_point_mismatch')
        return RecursiveVerification(True,('current_ranked_witnesses_and_final_closure' if completeness_mode=='closure' else 'current_ranked_witnesses_and_replay') if completeness else 'current_witnesses_only',e.work,completeness)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return RecursiveVerification(False,str(ex),e.work,False)

@dataclass(frozen=True)
class CertifiedRecursiveRead:
    status:str
    reason:str
    result:RecursiveResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False

def certified_recursive_read(binding,world,pin,query,laws,*,total_work_units:int,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),method='delta',completeness_mode='closure'):
    """Pooled end-to-end admission: no result until independent certificate.

    Per-phase structural caps are both enforced. The total logical work cap
    covers read and independent verification; caller's separate authority
    pin-creation cost is not included (identical for paired read methods).
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    r=recursive_reason(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),method=method,catalog_budget=catalog_budget)
    if not r.complete:return CertifiedRecursiveRead(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_recursive(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,completeness=True,completeness_mode=completeness_mode)
    if not v.ok:return CertifiedRecursiveRead('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return CertifiedRecursiveRead(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)
