"""Same-current explicit multi-root right-regular HKB product closure.

One exact caller-complete pin/law menu, same typed open query predicate and
scope, distinct actual named roots. Share query-local actual product-state
transition/acceptance reads; root membership masks never conflate identity.
Synchronous root-specific ranked parent groups, exact observed status per
root, independent fresh current rooted soundness and all-transition mask
closure. Atomic refusal on any required actual functional conflict or cap.
No global graph/index, cross-call cache, truth/support promotion or native.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .proofs import Query,Receipt,MAX_WORK
from .law_catalog import CatalogBudget,CatalogPin
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .slot_signatures import SlotSignature,slot_signature
from .regular_recursive import (_Regular,_Ineligible,ProductState,Production,ObservedHop,ProductLink,RegularValue,RegularResult)

MAX_ROOTS=128

@dataclass(frozen=True)
class RootLinkGroup:
    link:ProductLink
    roots:int

@dataclass(frozen=True)
class RootAcceptGroup:
    value:RegularValue
    roots:int

@dataclass(frozen=True)
class RootAnswer:
    object:str
    status:str
    rank:int
    acceptance:int

@dataclass(frozen=True)
class RootClosure:
    query:Query
    status:str
    values:tuple[RootAnswer,...]
    missing_guards:tuple[tuple[str,str],...]

@dataclass(frozen=True)
class MultiRootRegularResult:
    status:str
    reason:str
    pin:CatalogPin
    queries:tuple[Query,...]
    productions:tuple[Production,...]
    link_groups:tuple[RootLinkGroup,...]
    acceptance_groups:tuple[RootAcceptGroup,...]
    roots:tuple[RootClosure,...]
    work:int
    rows:int
    slots:int
    states:int
    product_states:int
    root_state_incidence:int
    complete:bool
    method:str
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False
    @property
    def certificate(self):return sha256(json.dumps(asdict(self),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

@dataclass(frozen=True)
class MultiRootVerification:
    ok:bool
    reason:str
    work:int
    demand_masks:tuple[tuple[str,str,int],...]|None=None
    capture_work:int=0
    slot_signatures:tuple[SlotSignature,...]|None=None

@dataclass(frozen=True)
class MultiRootCertified:
    status:str
    reason:str
    result:MultiRootRegularResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class MultiRootView:
    root:Query
    view:RegularResult|None
    work:int
    complete:bool
    reason:str
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False


def _text(x):return type(x) is str and 0<len(x)<=256 and bool(x.strip()) and '\x00' not in x

def _queries(queries):
    if type(queries) is not tuple or not 1<=len(queries)<=MAX_ROOTS or not all(type(q) is Query and q.object is None and _text(q.subject) and _text(q.predicate) for q in queries):raise _Refuse('explicit_bounded_open_root_queries_required')
    pred=queries[0].predicate
    if any(q.predicate!=pred for q in queries) or len({q.subject for q in queries})!=len(queries):raise _Refuse('distinct_same_typed_role_roots_required')
    return pred


def _bits(x):
    while x:
        bit=x&-x;x^=bit;yield bit.bit_length()-1


class _Multi(_Regular):
    def __init__(self,binding,world,pin,queries,laws,budget,catalog_budget):
        # Invalid query shapes refused before invoking any actual engine; the
        # harmless placeholder never passes the shape validation.
        first=queries[0] if type(queries) is tuple and queries and type(queries[0]) is Query else Query('','')
        super().__init__(binding,world,pin,first,laws,budget,catalog_budget)
        self.queries=queries;self.words=1;self.allbits=0;self.groups=[];self.accepts=[];self.reached={};self.seen_values={};self.answers=[];self.missing_masks={};self.cache={};self.incidences=0;self.output_count=0;self.cache_entries=0
    def preflight_multi(self):
        pred=_queries(self.queries);self.charge(len(self.queries));super().preflight()
        role=self.engine.role(pred)
        if any(self.world.entities.get(q.subject)!=role.domain for q in self.queries):raise _Refuse('ill_typed_root_subject')
        self.words=max(1,(len(self.queries)+63)//64);self.allbits=(1<<len(self.queries))-1;self.answers=[{} for _ in self.queries]
    def _cap_entries(self,n=1):
        if len(self.groups)+len(self.accepts)+self.output_count+n>self.b.max_values:raise _Stop('batch_proof_or_output_limit')
    def state_data(self,x):
        self.charge()
        if x in self.cache:return self.cache[x]
        if len(self.cache)>=self.b.max_values:raise _Stop('batch_product_state_limit')
        # All actual observations and all terminal/prefix alternatives read;
        # retain one valid acceptance/transition witness per endpoint/state.
        accepts={};edges={};missing=set()
        for v,rs in self.read(x.subject,x.predicate).items():
            self.state(1+len(rs))
            if len(accepts)>=self.b.max_values:raise _Stop('batch_acceptance_frontier_limit')
            accepts[v]=(None,(),None,rs)
        for p in self.by[x.predicate]:
            active,g=self.guard(x.subject,p)
            if p.guard:
                gp,gv=p.guard;self.charge()
                if not self.slots[x.subject,gp]:missing.add((x.subject,gp))
            if not active:continue
            for v,hops in self.paths(x.subject,p.prefix).items():
                self.state()
                if p.tail is None:accepts.setdefault(v,(p.key,hops,g,()))
                else:edges.setdefault(ProductState(v,p.tail),(p.key,hops,g))
        self.cache_entries+=len(accepts)+len(edges)+len(missing);self.charge(len(accepts)+len(edges)+len(missing))
        if self.cache_entries>self.b.max_states:raise _Stop('batch_cached_transition_limit')
        z=(tuple(accepts.items()),tuple(edges.items()),tuple(sorted(missing)));self.cache[x]=z;return z
    def add_link(self,link,bits):
        self._cap_entries();self.state(1+len(link.hops)+sum(len(h.receipts) for h in link.hops)+(len(link.guard.receipts)+1 if link.guard else 0)+self.words)
        if link.depth>self.b.max_rank:raise _Stop('root_rank_limit')
        self.incidences+=bits.bit_count()
        if self.incidences>self.b.max_states:raise _Stop('root_state_incidence_limit')
        self.groups.append(RootLinkGroup(link,bits));self.reached[link.state]=self.reached.get(link.state,0)|bits
    def add_accept(self,x,depth,v,data,bits):
        self.charge(self.words);fresh=bits&~self.seen_values.get(v,0)
        if not fresh:return
        p,hs,g,rs=data;rank=depth+int(p is not None)
        if rank>self.b.max_rank:raise _Stop('acceptance_rank_limit')
        n=fresh.bit_count();self._cap_entries(1+n);self.state(1+len(hs)+sum(len(h.receipts) for h in hs)+len(rs)+(len(g.receipts)+1 if g else 0)+self.words)
        status='observed' if depth==0 and p is None else 'conditional_law'
        i=len(self.accepts);self.accepts.append(RootAcceptGroup(RegularValue(v,status,x,rank,p,hs,g,rs),fresh));self.seen_values[v]=self.seen_values.get(v,0)|fresh;self.output_count+=n
        for k in _bits(fresh):self.charge();self.answers[k][v]=RootAnswer(v,status,rank,i)
    def wave(self,first):
        front=first;depth=0
        while front:
            nxt={}
            for x,bits in front.items():
                self.state(self.words);accepts,edges,missing=self.state_data(x)
                for key in missing:self.charge(self.words);self.missing_masks[key]=self.missing_masks.get(key,0)|bits
                for v,data in accepts:self.add_accept(x,depth,v,data,bits)
                for y,(p,hs,g) in edges:
                    self.charge(self.words);delta=bits&~self.reached.get(y,0)
                    if not delta:continue
                    self.add_link(ProductLink(y,x,depth+1,p,hs,g),delta);self.charge(self.words);nxt[y]=nxt.get(y,0)|delta
            front=nxt;depth+=1
    def evaluate_multi(self,method):
        first={}
        for i,q in enumerate(self.queries):
            root=ProductState(q.subject,q.predicate);bits=1<<i;self.add_link(ProductLink(root,None,0),bits)
            first[root]=bits
        if method=='packed':self.wave(first)
        else:
            # Strong direct scalar control shares the exact actual state-data
            # cache and independent batch certificate, but propagates each
            # explicit root on its own. Root masks remain disjoint bits.
            for root,bits in first.items():self.wave({root:bits})
        missing=[[] for _ in self.queries];self.charge(len(missing)+len(self.missing_masks))
        for key,bits in self.missing_masks.items():
            for i in _bits(bits):self.charge();missing[i].append(key)
        roots=[]
        for i,q in enumerate(self.queries):
            vs=self.answers[i];self.charge(len(vs)*(1+len(vs).bit_length())+len(missing[i])*(1+len(missing[i]).bit_length()))
            values=tuple(vs[v] for v in sorted(vs));status='unknown' if not values else 'fact' if all(v.status=='observed' for v in values) else 'conditional_derived'
            roots.append(RootClosure(q,status,values,tuple(sorted(missing[i]))))
        return tuple(roots)
    def run_multi(self,method):
        try:
            self.preflight_multi();roots=self.evaluate_multi(method);self.charge(len(self.groups)+len(self.accepts)+len(roots))
            return MultiRootRegularResult('complete_current_multi_root','exact_root_specific_right_regular_product_closures',self.pin,self.queries,self.productions,tuple(self.groups),tuple(self.accepts),roots,self.engine.work,self.rows,len(self.slots),self.states,len(self.reached),self.incidences,True,method)
        except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
            status='ineligible' if isinstance(ex,_Ineligible) else 'hypothesis' if isinstance(ex,_Stop) else 'refused'
            return MultiRootRegularResult(status,str(ex),self.pin,self.queries if type(self.queries) is tuple and len(self.queries)<=MAX_ROOTS else (),(),(),(),(),self.engine.work,self.rows,len(self.slots),self.states,len(self.reached),self.incidences,False,method)


def multi_root_regular_read(binding,world,pin,queries,laws,*,method,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(method) is not str or method not in ('packed','scalar'):raise ValueError('explicit bounded root batch method required')
    return _Multi(binding,world,pin,queries,laws,budget,catalog_budget).run_multi(method)


def _hop(e,h,a,p,v=None):
    if type(h) is not ObservedHop or not all(type(x) is str for x in (h.subject,h.predicate,h.object)) or h.subject!=a or h.predicate!=p or v is not None and h.object!=v or type(h.receipts) is not tuple or not 1<=len(h.receipts)<=e.b.max_rows:raise _Refuse('invalid_current_witness_hop')
    e.state(1+len(h.receipts))
    if not all(type(r) is Receipt and all(type(x) is str for x in (r.id,r.source,r.version,r.scope_version)) for r in h.receipts) or e.read(a,p).get(h.object)!=h.receipts:raise _Refuse('actual_witness_receipt_mismatch')
    return h.object

def _path(e,x,p,hops,guard):
    if type(hops) is not tuple or len(hops)!=len(p.prefix):raise _Refuse('witness_prefix_length')
    active,actual=e.guard(x.subject,p)
    if not active or actual!=guard:raise _Refuse('witness_guard_mismatch')
    if p.guard:_hop(e,guard,x.subject,p.guard[0],p.guard[1])
    elif guard is not None:raise _Refuse('unexpected_guard_witness')
    a=x.subject
    for role,h in zip(p.prefix,hops):a=_hop(e,h,a,role)
    return a


def verify_multi_root_regular(binding,world,laws,result,*,pin,queries,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),capture_demand_masks=False,capture_slot_signatures=False):
    """Independent exact per-root rank soundness and all enabled transition
    mask closure. Fresh actual current reads, no producer cache/transition
    table. Each root's exact current observations/acceptances/missing guards.
    """
    e=_Multi(binding,world,pin,queries,laws,budget,catalog_budget)
    capture=0;demands={}
    def record(a,p,bits):
        nonlocal capture
        if capture_demand_masks or capture_slot_signatures:
            e.charge(e.words);capture+=e.words;demands[a,p]=demands.get((a,p),0)|bits
    try:
        if type(capture_demand_masks) is not bool or type(capture_slot_signatures) is not bool:raise _Refuse("explicit_boolean_demand_capture_required")
        if type(result) is not MultiRootRegularResult or type(result.pin) is not CatalogPin or result.pin!=pin or type(result.queries) is not tuple or result.queries!=queries or result.complete is not True or result.status!='complete_current_multi_root' or result.execution_permitted is not False or result.write_permitted is not False or result.hkb_support_qualified is not False or type(result.method) is not str or result.method not in ('packed','scalar') or not all(type(v) is tuple for v in (result.link_groups,result.acceptance_groups,result.roots)):raise _Refuse('invalid_multi_root_result')
        e.preflight_multi();w=e.words;allbits=e.allbits;byid={p.key:p for p in e.productions};e.charge(len(byid))
        if type(result.productions) is not tuple or len(result.productions)>budget.max_laws or not all(type(p) is Production and all(_text(x) for x in (p.key,p.head)) and type(p.prefix) is tuple and len(p.prefix)<=4 and all(_text(x) for x in p.prefix) and (p.tail is None or _text(p.tail)) and (p.guard is None or type(p.guard) is tuple and len(p.guard)==2 and all(_text(x) for x in p.guard)) for p in result.productions):raise _Refuse('malformed_productions')
        e.charge(len(result.productions)+sum(len(p.prefix)+int(p.guard is not None) for p in result.productions))
        if result.productions!=e.productions or len(result.roots)!=len(queries) or not all(type(q) is Query for q in result.queries):raise _Refuse('production_or_root_count_mismatch')
        if len(result.link_groups)+len(result.acceptance_groups)>budget.max_values:raise _Stop('batch_proof_limit')
        expected_roots={ProductState(q.subject,q.predicate):1<<i for i,q in enumerate(queries)};e.charge(len(expected_roots));root_seen=0;reach={};rank_masks={};support=0
        for g in result.link_groups:
            e.state(w)
            if type(g) is not RootLinkGroup or type(g.roots) is not int or not 0<g.roots<=allbits or type(g.link) is not ProductLink:raise _Refuse('invalid_root_link_mask')
            l=g.link;bits=g.roots;x=l.state
            if type(x) is not ProductState or not all(_text(v) for v in (x.subject,x.predicate)) or type(l.depth) is not int or not 0<=l.depth<=budget.max_rank or l.production is not None and type(l.production) is not str or type(l.hops) is not tuple:raise _Refuse('invalid_root_link_shape')
            if reach.get(x,0)&bits:raise _Refuse('duplicate_root_state_incidence')
            if l.parent is None:
                if l.depth or l.production is not None or l.hops or l.guard is not None or expected_roots.get(x)!=bits or root_seen&bits:raise _Refuse('incorrect_root_identity')
                root_seen|=bits
            else:
                if type(l.parent) is not ProductState or not l.depth or bits&~rank_masks.get((l.parent,l.depth-1),0):raise _Refuse('unrooted_root_specific_rank')
                p=byid.get(l.production)
                if p is None or p.head!=l.parent.predicate or p.tail!=x.predicate or _path(e,l.parent,p,l.hops,l.guard)!=x.subject:raise _Refuse('root_link_transition_mismatch')
            support+=bits.bit_count();e.charge(w)
            if support>budget.max_states:raise _Stop('root_state_incidence_limit')
            reach[x]=reach.get(x,0)|bits;rank_masks[x,l.depth]=rank_masks.get((x,l.depth),0)|bits
        if root_seen!=allbits or len(reach)>budget.max_values:raise _Refuse('missing_explicit_root')
        # Current independent set closure per state and root mask. Exact
        # root-direct observations and per-root missing guard provenance.
        expected={};direct={};missing={}
        for x,bits in reach.items():
            e.state(w);record(x.subject,x.predicate,bits);obs=e.read(x.subject,x.predicate);e.charge(w*len(obs))
            root_bit=expected_roots.get(x,0)
            for v in obs:
                if v not in expected and len(expected)>=budget.max_values:raise _Stop('expected_output_limit')
                expected[v]=expected.get(v,0)|bits
                if root_bit:direct[v]=direct.get(v,0)|root_bit
            for p in e.by[x.predicate]:
                active,_=e.guard(x.subject,p)
                if p.guard:
                    gp,gv=p.guard;e.charge(w);record(x.subject,gp,bits)
                    if not e.slots[x.subject,gp]:missing[x.subject,gp]=missing.get((x.subject,gp),0)|bits
                if not active:continue
                front={x.subject}
                for pred in p.prefix:
                    nxt=set();e.charge(len(front)*(1+len(front).bit_length()))
                    for u in sorted(front):
                        record(u,pred,bits);vs=e.read(u,pred);e.state(len(vs));nxt.update(vs)
                        if len(nxt)>budget.max_values:raise _Stop('prefix_frontier_limit')
                    front=nxt
                    if not front:break
                e.state(w*len(front))
                if p.tail is None:
                    for v in front:
                        if v not in expected and len(expected)>=budget.max_values:raise _Stop('expected_output_limit')
                        expected[v]=expected.get(v,0)|bits
                else:
                    for v in front:
                        if bits&~reach.get(ProductState(v,p.tail),0):raise _Refuse('omitted_root_enabled_transition')
        # Every public acceptance has an actual ordered witness rooted in
        # exactly its claimed root mask; compare independent exact union.
        actual={};answers=[{} for _ in queries];answer_count=0
        for i,g in enumerate(result.acceptance_groups):
            e.state(w)
            if type(g) is not RootAcceptGroup or type(g.roots) is not int or not 0<g.roots<=allbits or type(g.value) is not RegularValue:raise _Refuse('invalid_acceptance_mask')
            v=g.value;bits=g.roots;x=v.terminal
            if type(x) is not ProductState or not _text(v.object) or type(v.rank) is not int or not 0<=v.rank<=budget.max_rank or type(v.status) is not str or v.production is not None and type(v.production) is not str or type(v.hops) is not tuple or type(v.observed_receipts) is not tuple or actual.get(v.object,0)&bits:raise _Refuse('invalid_or_duplicate_acceptance')
            if v.production is None:
                if v.hops or v.guard is not None or not v.observed_receipts:raise _Refuse('invalid_observed_acceptance')
                _hop(e,ObservedHop(x.subject,x.predicate,v.object,v.observed_receipts),x.subject,x.predicate,v.object);depth=v.rank
            else:
                p=byid.get(v.production)
                if p is None or p.head!=x.predicate or p.tail is not None or v.observed_receipts or v.rank<1 or _path(e,x,p,v.hops,v.guard)!=v.object:raise _Refuse('invalid_terminal_acceptance')
                depth=v.rank-1
            if bits&~rank_masks.get((x,depth),0):raise _Refuse('acceptance_not_grounded_for_root')
            observed_bits=bits&direct.get(v.object,0)
            if observed_bits:
                if observed_bits!=bits or v.status!='observed' or v.production is not None or bits!=expected_roots.get(x) or depth!=0:raise _Refuse('root_direct_observation_not_preserved')
            elif v.status!='conditional_law':raise _Refuse('incorrect_conditional_status')
            actual[v.object]=actual.get(v.object,0)|bits;e.charge(w)
            answer_count+=bits.bit_count()
            if len(result.link_groups)+len(result.acceptance_groups)+answer_count>budget.max_values:raise _Stop('root_output_limit')
            for k in _bits(bits):e.charge();answers[k][v.object]=RootAnswer(v.object,v.status,v.rank,i)
        e.charge(w*(len(actual)+len(expected)))
        if actual!=expected:raise _Refuse('root_acceptance_membership_incomplete')
        root_missing=[[] for _ in queries];e.charge(len(queries)+len(missing))
        for key,bits in missing.items():
            for k in _bits(bits):e.charge();root_missing[k].append(key)
        total_values=0
        for i,r in enumerate(result.roots):
            e.state()
            if type(r) is not RootClosure or type(r.query) is not Query or r.query!=queries[i] or type(r.status) is not str or type(r.values) is not tuple or type(r.missing_guards) is not tuple or len(r.missing_guards)>budget.max_demands or not all(type(x) is tuple and len(x)==2 and all(_text(v) for v in x) for x in r.missing_guards):raise _Refuse('invalid_root_readout')
            total_values+=len(r.values)
            if len(result.link_groups)+len(result.acceptance_groups)+total_values>budget.max_values:raise _Stop('root_output_limit')
            vs=answers[i];e.charge(len(vs)*(1+len(vs).bit_length())+len(root_missing[i])*(1+len(root_missing[i]).bit_length()));expected_values=tuple(vs[x] for x in sorted(vs));status='unknown' if not expected_values else 'fact' if all(v.status=='observed' for v in expected_values) else 'conditional_derived'
            if not all(type(v) is RootAnswer and _text(v.object) and type(v.rank) is int and type(v.acceptance) is int and type(v.status) is str for v in r.values) or r.values!=expected_values or r.status!=status or r.missing_guards!=tuple(sorted(root_missing[i])):raise _Refuse('root_specific_output_or_missing_guard_mismatch')
        if type(result.product_states) is not int or type(result.root_state_incidence) is not int or result.product_states!=len(reach) or result.root_state_incidence!=support:raise _Refuse('root_incidence_receipt_mismatch')
        if capture_demand_masks or capture_slot_signatures:
            n=len(demands)*(1+len(demands).bit_length());e.charge(n);capture+=n
            if set(demands)!=set(e.slots):raise _Refuse('nonexact_demand_slot_capture')
            packed=tuple((a,p,bits) for (a,p),bits in sorted(demands.items()))
        else:packed=None
        signatures=None
        if capture_slot_signatures:
            start=e.engine.work;signatures=tuple(slot_signature((a,p),e.slots[a,p],e.charge) for a,p,_ in packed);capture+=e.engine.work-start
        return MultiRootVerification(True,'independent_current_each_root_rank_and_complete_enabled_transition_closure',e.engine.work,packed,capture,signatures)
    except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return MultiRootVerification(False,str(ex),e.engine.work)


def certified_multi_root_regular_read(binding,world,pin,queries,laws,*,method,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded root batch total work required')
    r=multi_root_regular_read(binding,world,pin,queries,laws,method=method,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return MultiRootCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_multi_root_regular(binding,world,laws,r,pin=pin,queries=queries,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    return MultiRootCertified(r.status if v.ok else 'hypothesis',v.reason,r if v.ok else None,r.work,v.work,r.work+v.work,v.ok)


def export_multi_root_view(result,root,*,total_work_units,budget=RecursiveBudget()):
    """Bounded structural single-root RegularResult view, not current
    independent authority. Replay original verify_regular if needed and use
    existing expand_regular_witness for ordered actual selected target.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded root export work required')
    work=0
    def pay(n=1):
        nonlocal work
        if work+n>total_work_units:raise _Stop('root_export_work_limit')
        work+=n
    try:
        pay()
        if type(result) is not MultiRootRegularResult or result.complete is not True or type(root) is not Query or type(result.queries) is not tuple or not 1<=len(result.queries)<=MAX_ROOTS or type(result.link_groups) is not tuple or type(result.acceptance_groups) is not tuple or len(result.link_groups)+len(result.acceptance_groups)>budget.max_values or type(result.roots) is not tuple or len(result.roots)!=len(result.queries):raise _Refuse('invalid_multi_root_export')
        pay(len(result.queries));i=result.queries.index(root);r=result.roots[i];bit=1<<i;tree=[];values=[]
        if type(r) is not RootClosure or r.query!=root or type(r.values) is not tuple or len(r.values)>budget.max_values:raise _Refuse('invalid_root_readout')
        for g in result.link_groups:
            pay()
            if type(g) is not RootLinkGroup or type(g.roots) is not int or type(g.link) is not ProductLink:raise _Refuse('invalid_root_link_group')
            if bit&g.roots:tree.append(g.link)
        for a in r.values:
            pay()
            if type(a) is not RootAnswer or type(a.acceptance) is not int or not 0<=a.acceptance<len(result.acceptance_groups):raise _Refuse('invalid_root_acceptance')
            g=result.acceptance_groups[a.acceptance]
            if type(g) is not RootAcceptGroup or type(g.roots) is not int or not bit&g.roots or type(g.value) is not RegularValue or (g.value.object,g.value.status,g.value.rank)!=(a.object,a.status,a.rank):raise _Refuse('foreign_root_acceptance')
            values.append(g.value)
        if len(tree)+len(values)>budget.max_values:raise _Stop('root_export_value_limit')
        pay(len(tree)+len(values)+len(r.missing_guards))
        view=RegularResult(r.status,'structural_export_from_current_multi_root_batch',root,result.pin,result.productions,tuple(tree),tuple(values),r.missing_guards,work,0,0,0,True)
        return MultiRootView(root,view,work,True,'single_root_structural_view_requires_current_verification')
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return MultiRootView(root,None,work,False,str(ex))
