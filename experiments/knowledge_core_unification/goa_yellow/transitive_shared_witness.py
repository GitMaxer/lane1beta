"""Same-call explicit shared ordered target-proof DAG for transitive copy-SCC.

No new closure semantics. A current complete compact forest is certified by
its own independent operator. This optional materializer reuses balanced
contiguous dyadic path segments and interned actual/copy/binary nodes among
explicit target requests, including a virtual nonempty root-cycle leaf.
No cross-call state/cache, source authority, native execution or HKB writes.
"""
from dataclasses import dataclass,replace
from .proofs import Query,Receipt,MAX_WORK
from .nested_reasoning import Claim
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse,RankedNode
from .law_catalog import CatalogBudget,CatalogPin
from .transitive_copy_scc import (TransitiveSCCResult,TransitiveSCCShape,TransitiveLink,TransitiveValue,RootCycle,
    BaseEdgeWitness,_Expansion,_Transitive,_shape_guard,_edge_shape,_receipts_shape,
    expand_transitive_witness,certified_transitive_scc_read,TransitiveSCCVerification)

@dataclass(frozen=True)
class SharedTransitiveWitness:
    targets:tuple[str,...]
    roots:tuple[tuple[str,int],...]
    nodes:tuple[RankedNode,...]
    work:int
    segment_entries:int
    intern_hits:int
    complete:bool
    reason:str
    method:str
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

@dataclass(frozen=True)
class CertifiedSharedTransitiveWitness:
    status:str
    reason:str
    closure:TransitiveSCCResult|None
    witness:SharedTransitiveWitness|None
    closure_work:int
    expansion_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

class _Intern(_Expansion):
    def __init__(self,cap,budget):super().__init__(cap,budget);self.ix={};self.hits=0;self.operations=0
    def operation(self):
        self.charge();self.operations+=1
        if self.operations>self.b.max_states:raise _Stop('shared_expansion_state_limit')
    def node(self,claim,kind,receipts=(),law=None,children=(),guard=None):
        # Intern only actual materialized proof structure, never infer from
        # matching claim labels alone. Exact receipts/law/children/guard all
        # participate; source versions retained in each actual receipt.
        self.operation();self.charge(1+len(receipts)+len(children)+int(guard is not None))
        k=(claim,kind,receipts,law,children,guard);old=self.ix.get(k)
        if old is not None:self.hits+=1;return old
        i=super().node(claim,kind,receipts=receipts,law=law,children=children,guard=guard);self.ix[k]=i;return i


def expand_shared_transitive_witness(result,targets,*,total_work_units,method,budget=RecursiveBudget()):
    """Structural materialization only. Explicit distinct available targets,
    one shared ordered proof DAG. `dyadic` and strong `interned_balanced` use
    same current compact base paths; `merge_balanced` merges fully separate
    existing balanced expansions and charges all work.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(method) is not str or method not in ('dyadic','interned_balanced','merge_balanced'):raise ValueError('bounded explicit shared witness method required')
    e=_Intern(total_work_units,budget);segments={};roots=[];outside_work=0
    def out(complete,reason):
        r=SharedTransitiveWitness(targets if type(targets) is tuple and len(targets)<=256 else (),tuple(roots) if complete else (),tuple(e.nodes) if complete else (),e.work+outside_work,len(segments),e.hits,complete,reason,method)
        assert r.work<=total_work_units;return r
    try:
        e.charge()
        if type(targets) is not tuple or not 1<=len(targets)<=256 or not all(type(t) is str and 0<len(t)<=256 and t.strip() and '\x00' not in t for t in targets) or len(set(targets))!=len(targets):raise _Refuse('explicit_distinct_known_targets_required')
        if type(result) is not TransitiveSCCResult or result.complete is not True or type(result.shape) is not TransitiveSCCShape or type(result.query) is not Query or type(result.tree) is not tuple or type(result.values) is not tuple or len(result.tree)+len(result.values)+int(result.root_cycle is not None)>budget.max_values:raise _Refuse('complete_compact_result_required')
        s=result.shape;_shape_guard(s,budget,e.charge);rep=s.representative;q=result.query.subject;e.charge(len(result.values)+len(result.tree)+len(targets))
        if not all(type(x) is TransitiveLink and type(x.entity) is str and (x.parent is None or type(x.parent) is str) and type(x.depth) is int and 0<=x.depth<=budget.max_values for x in result.tree) or not all(type(x) is TransitiveValue and type(x.object) is str and type(x.rank_bound) is int and type(x.status) is str for x in result.values):raise _Refuse('invalid_compact_links')
        byv={v.object:v for v in result.values};links={l.entity:l for l in result.tree}
        if len(links)!=len(result.tree) or len(byv)!=len(result.values) or q not in links or links[q].parent is not None or links[q].depth!=0 or not set(targets)<=byv.keys():raise _Refuse('unavailable_or_invalid_target')
        cycle_key=('root_cycle',q) # local structural identifier, never entity ID
        if result.root_cycle is not None:
            c=result.root_cycle
            if type(c) is not RootCycle or type(c.parent) is not str or c.parent not in links or type(c.depth) is not int or not 1<=c.depth<=budget.max_values or c.depth!=links[c.parent].depth+1:raise _Refuse('invalid_nonempty_root_cycle')
        else:c=None
        # Compact proof has exact current shape; actual receipt authority only
        # in independent current combined verifier, not in this materializer.
        cp={x.key:x for x in s.copies};term={x.key:x for x in s.terminals};binary=next(x for x in s.concatenations if x.key==s.binary_law);to=dict(s.to_representative);fr=dict(s.from_representative)
        e.charge(len(cp)+len(term)+len(to)+len(fr))
        def info(end):
            e.operation()
            if end==cycle_key:
                if c is None:raise _Refuse('missing_nonempty_root_cycle')
                return c.parent,q,c.edge,c.depth
            l=links[end]
            if l.parent is None or l.parent not in links or l.depth!=links[l.parent].depth+1 or l.edge is None:raise _Refuse('unrooted_path_segment')
            return l.parent,l.entity,l.edge,l.depth
        def obs(h):return e.node(Claim(h.subject,h.predicate,h.object),'observed',receipts=h.receipts)
        def convert(i,path):
            for k in path:
                e.operation();c=cp[k];n=e.nodes[i]
                if n.claim.predicate!=c.body:raise _Refuse('copy_path_mismatch')
                i=e.node(Claim(n.claim.subject,c.head,n.claim.object),'conditional_law',law=c.key,children=(i,))
            return i
        def base(a,b,w):
            _edge_shape(w,budget,e.charge)
            if w.law is None:
                if len(w.hops)!=1:raise _Refuse('observed_edge_shape')
                i=obs(w.hops[0])
            else:
                t=term[w.law];children=tuple(obs(h) for h in w.hops);guard=obs(w.guard) if w.guard else None;i=e.node(Claim(a,t.head,b),'conditional_law',law=t.key,children=children,guard=guard)
            z=convert(i,to[w.role]);n=e.nodes[z]
            if n.claim!=Claim(a,rep,b):raise _Refuse('base_representative_mismatch')
            return z
        def compose(i,j):
            e.operation();i=convert(i,fr[binary.path[0]]);j=convert(j,fr[binary.path[1]])
            first,last=e.nodes[i].claim,e.nodes[j].claim
            if first.object!=last.subject:raise _Refuse('ordered_binary_segment_mismatch')
            k=e.node(Claim(first.subject,binary.head,last.object),'conditional_law',law=binary.key,children=(i,j));return convert(k,to[binary.head])
        def segment(end,k):
            e.operation();key=end,k
            if key in segments:return segments[key]
            if len(segments)>=budget.max_states:raise _Stop('dyadic_segment_limit')
            parent,v,w,depth=info(end)
            if not 0<=k<=depth.bit_length() or depth<(1<<k):raise _Refuse('dyadic_length_exceeds_path')
            if k==0:start,i=parent,base(parent,v,w)
            else:
                middle,j=segment(end,k-1);start,i=segment(middle,k-1);i=compose(i,j)
            e.charge()
            if len(segments)>=budget.max_states:raise _Stop('dyadic_segment_limit')
            segments[key]=(start,i);return start,i
        def balanced(edges,lo,hi):
            e.operation()
            if hi-lo==1:return base(*edges[lo])
            mid=(lo+hi)//2;return compose(balanced(edges,lo,mid),balanced(edges,mid,hi))
        for t in targets:
            e.operation();end=cycle_key if t==q else t
            if t==q and c is None:raise _Refuse('missing_nonempty_root_cycle')
            if method=='dyadic':
                d=c.depth if t==q else links[t].depth
                if d<1:raise _Refuse('empty_path_not_evidence')
                # Right-to-left decomposition by increasing set bits. The
                # suffix composed so far is shorter than the next power-of-two
                # prefix, so total proof height stays <= ceil(log2 d).
                remaining=d;k=0;i=None
                while remaining:
                    e.operation()
                    if remaining&1:
                        end,j=segment(end,k);i=j if i is None else compose(j,i)
                    remaining>>=1;k+=1
                if end!=q or i is None:raise _Refuse('dyadic_unrooted_path')
            elif method=='interned_balanced':
                edges=[];seen=set()
                while end!=q:
                    e.operation()
                    if end in seen or len(edges)>=budget.max_values:raise _Refuse('cycle_or_unbounded_base_path')
                    seen.add(end);parent,v,w,_=info(end);edges.append((parent,v,w));end=parent
                if not edges:raise _Refuse('empty_path_not_evidence')
                e.charge(len(edges));edges.reverse();i=balanced(edges,0,len(edges))
            else:
                # Strong merge control: exact prior independent expansion
                # structure and then intern every node in one shared DAG.
                x=expand_transitive_witness(result,t,total_work_units=total_work_units-outside_work-e.work,budget=budget)
                outside_work+=x.work;e.cap=total_work_units-outside_work
                if not x.complete:raise _Stop('separate_expansion:'+x.reason)
                local={}
                for n in x.nodes:
                    e.operation();child=tuple(local[j] for j in n.children);guard=local[n.guard] if n.guard is not None else None
                    local[n.id]=e.node(n.claim,n.kind,receipts=n.receipts,law=n.law,children=child,guard=guard)
                i=local[len(x.nodes)-1]
            n=e.nodes[i];v=byv[t];e.charge()
            if n.claim!=Claim(q,rep,t) or n.rank>v.rank_bound or (n.kind=='observed')!=(v.status=='observed'):raise _Refuse('shared_root_claim_or_rank_bound')
            roots.append((t,i))
        return out(True,'shared_balanced_ordered_proof_structure_only')
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError,StopIteration) as ex:return out(False,str(ex))


def verify_shared_transitive_witness(binding,world,laws,result,expanded,*,pin,query,targets,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent actual current source/rule/rank replay of all explicit root
    proofs once. Witness only, not completeness of compact membership result.
    """
    e=_Transitive(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not TransitiveSCCResult or result.complete is not True or type(result.pin) is not CatalogPin or result.pin!=pin or result.query!=query or type(expanded) is not SharedTransitiveWitness or expanded.complete is not True or expanded.execution_permitted is not False or expanded.write_permitted is not False or expanded.hkb_support_qualified is not False or type(expanded.nodes) is not tuple or not 1<=len(expanded.nodes)<=budget.max_values:raise _Refuse('invalid_current_shared_witness')
        if type(targets) is not tuple or not 1<=len(targets)<=256 or not all(type(t) is str and 0<len(t)<=256 and t.strip() and '\x00' not in t for t in targets) or len(set(targets))!=len(targets) or type(expanded.targets) is not tuple or expanded.targets!=targets or type(expanded.method) is not str or expanded.method not in ('dyadic','interned_balanced','merge_balanced') or type(expanded.roots) is not tuple or len(expanded.roots)!=len(targets) or type(result.values) is not tuple or len(result.values)>budget.max_values:raise _Refuse('invalid_explicit_shared_targets')
        _shape_guard(result.shape,budget,e.charge);e.preflight()
        if e.shape!=result.shape:raise _Refuse('shape_mismatch')
        e.charge(len(result.values)+len(targets))
        if not all(type(v) is TransitiveValue and type(v.object) is str and type(v.rank_bound) is int and type(v.status) is str for v in result.values):raise _Refuse('invalid_compact_values')
        values={v.object:v for v in result.values}
        if len(values)!=len(result.values):raise _Refuse('duplicate_compact_values')
        for i,n in enumerate(expanded.nodes):
            if type(n) is not RankedNode or type(n.id) is not int or n.id!=i or type(n.rank) is not int or not 0<=n.rank<=budget.max_rank or type(n.claim) is not Claim or type(n.children) is not tuple or len(n.children)>4 or type(n.receipts) is not tuple or len(n.receipts)>budget.max_rows:raise _Refuse('invalid_ranked_node')
            e.state(1+len(n.children)+len(n.receipts));c=n.claim
            if not all(type(x) is str for x in (c.subject,c.predicate,c.object,n.kind)) or n.law is not None and type(n.law) is not str:raise _Refuse('invalid_ranked_fields')
            if n.kind=='observed':
                _receipts_shape(n.receipts,budget,e.charge)
                if n.rank!=0 or n.law is not None or n.children or n.guard is not None or e.read(c.subject,c.predicate).get(c.object)!=n.receipts:raise _Refuse('actual_source_receipt_mismatch')
            elif n.kind=='conditional_law':
                law=e.actual_laws.get(n.law)
                if law is None or law.head!=c.predicate or n.receipts or len(n.children)!=len(law.path):raise _Refuse('current_law_mismatch')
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
                    if g.kind!='observed' or g.claim!=Claim(c.subject,*law.guard):raise _Refuse('guard_mismatch')
                    ranks.append(g.rank)
                elif n.guard is not None:raise _Refuse('unexpected_guard')
                if n.rank!=1+max(ranks):raise _Refuse('exact_rank_mismatch')
            else:raise _Refuse('invalid_node_kind')
        pending=[];seen=set()
        for target,root in zip(targets,expanded.roots):
            e.state()
            if type(root) is not tuple or len(root)!=2 or type(root[0]) is not str or root[0]!=target or type(root[1]) is not int or not 0<=root[1]<len(expanded.nodes) or target not in values:raise _Refuse('invalid_or_omitted_root')
            n=expanded.nodes[root[1]];v=values[target]
            if n.claim!=Claim(query.subject,query.predicate,target) or n.rank>v.rank_bound or (n.kind=='observed')!=(v.status=='observed'):raise _Refuse('root_claim_or_status_mismatch')
            pending.append(root[1])
        while pending:
            j=pending.pop();e.charge()
            if j in seen:continue
            seen.add(j);n=expanded.nodes[j];e.charge(len(n.children)+int(n.guard is not None));pending.extend(n.children)
            if n.guard is not None:pending.append(n.guard)
        if len(seen)!=len(expanded.nodes):raise _Refuse('extraneous_disconnected_proof_nodes')
        return TransitiveSCCVerification(True,'independent_current_all_explicit_ordered_witnesses_only',e.engine.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return TransitiveSCCVerification(False,str(ex),e.engine.work)


def certified_shared_transitive_witness(binding,world,pin,query,laws,*,targets,total_work_units,method,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """All-in current compact certificate + selected shared witness DAG +
    independent current DAG replay. No prior caller receipt reused as authority.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(method) is not str or method not in ('dyadic','interned_balanced','merge_balanced'):raise ValueError('bounded explicit total shared witness work required')
    c=certified_transitive_scc_read(binding,world,pin,query,laws,total_work_units=total_work_units,budget=budget,catalog_budget=catalog_budget)
    if not c.complete:return CertifiedSharedTransitiveWitness(c.status,c.reason,None,None,c.work,0,0,c.work,False)
    x=expand_shared_transitive_witness(c.result,targets,total_work_units=total_work_units-c.work,method=method,budget=budget)
    if not x.complete:return CertifiedSharedTransitiveWitness('hypothesis',x.reason,None,None,c.work,x.work,0,c.work+x.work,False)
    v=verify_shared_transitive_witness(binding,world,laws,c.result,x,pin=pin,query=query,targets=targets,budget=replace(budget,max_work_units=min(total_work_units-c.work-x.work,budget.max_work_units)),catalog_budget=catalog_budget)
    return CertifiedSharedTransitiveWitness(c.status if v.ok else 'hypothesis',v.reason,c.result if v.ok else None,x if v.ok else None,c.work,x.work,v.work,c.work+x.work+v.work,v.ok)
