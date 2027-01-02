"""Exact root-specific transitive copy-cone generalization (detached GOA).

All relevant intensional roles homogeneous set-valued T->T and every role
has an unguarded copy path TO requested representative r. Only r's copy SCC
must be strongly connected internally and contain one unguarded binary
composition whose head and both body roles lie in that root SCC. Other pure
intensional concatenations (even across lower components) are unguarded;
terminal extensional paths may have actual observed-only guards.

Root relation least fixed point equals B+ of all relevant actual observation
and terminal base edges. Lower roles need not equal root and are NEVER
reported as B+. Reuses existing compact actual base forest and structural
balanced witness expansion, independent root-cone current qualification.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
from .proofs import Query,MAX_WORK,Receipt
from .nested_reasoning import Claim
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse,RankedNode
from .law_catalog import CatalogBudget,CatalogPin
from .transitive_copy_scc import (_Transitive,_Ineligible,CopyDeclaration,ConcatenationDeclaration,TerminalDeclaration,
    TransitiveSCCShape,TransitiveSCCResult,TransitiveLink,TransitiveValue,RootCycle,BaseEdgeWitness,
    TransitiveSCCVerification,ExpandedTransitiveWitness,_shape_guard,_verify_edge,_receipts_shape,
    expand_transitive_witness)

@dataclass(frozen=True)
class TransitiveCopyConeResult:
    status:str
    reason:str
    pin:CatalogPin
    query:Query
    compact:TransitiveSCCResult|None
    root_copy_scc:tuple[str,...]
    inbound_roles:tuple[str,...]
    lower_roles:tuple[str,...]
    work:int
    complete:bool
    root_relation_only:bool=True
    lower_roles_equal_root_claimed:bool=False
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class TransitiveCopyConeCertified:
    status:str
    reason:str
    result:TransitiveCopyConeResult|None
    read_work:int
    verification_work:int
    work:int
    complete:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

class _Cone(_Transitive):
    def preflight(self):
        if type(self.q) is not Query or self.q.object is not None:raise _Refuse('open_typed_query_required')
        self.engine.preflight();by=self.engine.byhead;heads={h for h,ls in by.items() if ls};self.charge(len(by)+len(heads)*(1+len(heads).bit_length()));rep=self.q.predicate
        if len(heads)<2 or rep not in heads:raise _Ineligible('nontrivial_root_copy_cone_required')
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
                    t=TerminalDeclaration(l.key,h,l.path,l.guard);terms.append(t);self.term[t.key]=t
                else:raise _Ineligible('mixed_intensional_extensional_rule_unqualified')
        self.charge(sum(len(x)*(1+len(x).bit_length()) for x in (copies,cats,terms)));copies.sort();cats.sort();terms.sort()
        for ix in (outgoing,incoming):
            for k,ls in ix.items():self.charge(len(ls)*(1+len(ls).bit_length()));ls.sort()
        def routes(reverse):
            paths={rep:()};todo=deque([rep]);ix=incoming if reverse else outgoing
            while todo:
                h=todo.popleft();self.charge()
                for c in ix[h]:
                    self.charge();v=c.body if reverse else c.head
                    if v not in paths:
                        self.charge(1+len(paths[h]));paths[v]=(c.key,)+paths[h] if reverse else paths[h]+(c.key,);todo.append(v)
            return paths
        # All lower roles must copy upward to r. Outbound r paths need cover
        # only its own SCC; do NOT assert those paths to all lower roles.
        self.to,self.fr=routes(True),routes(False);self.charge(len(heads)+len(self.fr))
        if self.to.keys()!=heads:raise _Ineligible('relevant_role_has_no_unguarded_copy_path_to_root')
        root_scc=set(self.fr)
        if len(root_scc)<2:raise _Ineligible('nontrivial_root_copy_SCC_required')
        binary=None
        for c in cats:
            self.charge(1+len(c.path))
            if len(c.path)==2 and c.head in root_scc and all(p in root_scc for p in c.path):binary=c;break
        if binary is None:raise _Ineligible('binary_concatenation_inside_root_copy_SCC_required')
        compose=1+max(len(self.fr[binary.path[0]]),len(self.fr[binary.path[1]]))+len(self.to[binary.head]);self.charge(len(heads)+len(self.fr))
        self.shape=TransitiveSCCShape(rep,tuple(sorted(heads)),tuple(copies),tuple(cats),tuple(terms),binary.key,tuple(sorted(self.to.items())),tuple(sorted(self.fr.items())),compose)


def transitive_copy_cone_read(binding,world,pin,query,laws,*,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    e=_Cone(binding,world,pin,query,laws,budget,catalog_budget);c=e.run()
    if not c.complete:return TransitiveCopyConeResult(c.status,c.reason,pin,query,None,(),(),(),c.work,False)
    s=c.shape;root=tuple(r for r,_ in s.from_representative);lower=tuple(r for r in s.roles if r not in root)
    # Packaging of explicit role partitions also metered. No partial compact
    # result if even this bounded receipt cannot be formed.
    try:e.charge(len(s.roles)+len(root)+len(lower))
    except _Stop as ex:return TransitiveCopyConeResult('hypothesis',str(ex),pin,query,None,(),(),(),e.engine.work,False)
    c=replace(c,reason='exact_root_transitive_copy_cone_closure')
    return TransitiveCopyConeResult(c.status,'root_only_least_fixed_point_of_all_inbound_grounded_base_edges',pin,query,c,root,s.roles,lower,e.engine.work,True)


def verify_transitive_copy_cone(binding,world,laws,result,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent root-cone theorem qualification + current rooted base
    witness soundness and exact reachable-source closure. Never verify lower
    roles by using this root output. Reuses exact current base-edge validation.
    """
    e=_Cone(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not TransitiveCopyConeResult or type(result.pin) is not CatalogPin or result.pin!=pin or result.query!=query or result.complete is not True or result.root_relation_only is not True or result.lower_roles_equal_root_claimed is not False or result.hkb_support_qualified is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.compact) is not TransitiveSCCResult:raise _Refuse('invalid_root_cone_result')
        c=result.compact
        if c.pin!=pin or c.query!=query or c.complete is not True or c.execution_permitted is not False or c.write_permitted is not False or c.hkb_support_qualified is not False or c.status not in ('fact','conditional_derived','unknown') or type(c.tree) is not tuple or type(c.values) is not tuple or type(c.missing_guards) is not tuple or c.reason!='exact_root_transitive_copy_cone_closure':raise _Refuse('invalid_compact_root_result')
        if len(c.tree)+len(c.values)+int(c.root_cycle is not None)>budget.max_values or len(c.missing_guards)>budget.max_demands:raise _Stop('value_or_missing_guard_limit')
        _shape_guard(c.shape,budget,e.charge);e.preflight();s=e.shape;q=query.subject
        if s!=c.shape:raise _Refuse('root_cone_shape_mismatch')
        root=tuple(r for r,_ in s.from_representative);lower=tuple(r for r in s.roles if r not in root);e.charge(len(s.roles)+len(root)+len(lower))
        if not all(type(xs) is tuple and len(xs)<=budget.max_laws and all(type(x) is str for x in xs) for xs in (result.root_copy_scc,result.inbound_roles,result.lower_roles)):raise _Refuse('invalid_root_lower_scope_partition')
        if result.root_copy_scc!=root or result.inbound_roles!=s.roles or result.lower_roles!=lower:raise _Refuse('incorrect_root_lower_scope_partition')
        # Ranked compact tree: actual current valid base edge from previously
        # witnessed ancestor, independent of producer chosen BFS path.
        links={}
        for l in c.tree:
            e.state()
            if type(l) is not TransitiveLink or type(l.entity) is not str or l.parent is not None and type(l.parent) is not str or l.entity in links or not all(type(v) is int and v>=0 for v in (l.depth,l.max_base_rank,l.rank_bound)):raise _Refuse('invalid_tree_link')
            if l.parent is None:
                if l.entity!=q or l.edge is not None or (l.depth,l.max_base_rank,l.rank_bound)!=(0,0,0):raise _Refuse('invalid_root_sentinel')
            else:
                if l.parent not in links or l.entity==q:raise _Refuse('invalid_parent')
                _verify_edge(e,l.parent,l.entity,l.edge)
                if (l.depth,l.max_base_rank,l.rank_bound)!=e.rank(links[l.parent],l.edge):raise _Refuse('tree_rank_bound_mismatch')
            links[l.entity]=l
        if q not in links:raise _Refuse('missing_root_sentinel')
        if c.root_cycle is not None:
            z=c.root_cycle;e.state()
            if type(z) is not RootCycle or type(z.parent) is not str or z.parent not in links or not all(type(v) is int and v>=0 for v in (z.depth,z.max_base_rank,z.rank_bound)):raise _Refuse('invalid_root_cycle')
            _verify_edge(e,z.parent,q,z.edge)
            if (z.depth,z.max_base_rank,z.rank_bound)!=e.rank(links[z.parent],z.edge):raise _Refuse('root_cycle_rank_mismatch')
        # Separate current DFS reachable-source closure, driven by all actual
        # inbound role observations and complete terminal set frontiers, not
        # producer tree's enumeration or witnesses.
        pending=[q];reached={q};cycle=False
        while pending:
            a=pending.pop();e.state();values=set()
            for p in s.roles:
                obs=e.read(a,p);e.state(len(obs));values.update(obs)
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
            e.charge(len(values)*(1+len(values).bit_length()));cycle|=q in values
            for v in sorted(values):
                if v not in reached:
                    if len(reached)>=budget.max_values:raise _Stop('reachable_source_limit')
                    reached.add(v);pending.append(v)
        e.charge(len(reached)+len(links))
        if reached!=links.keys() or cycle!=(c.root_cycle is not None):raise _Refuse('root_reachability_or_nonempty_cycle_mismatch')
        expect=reached-{q}
        if cycle:expect.add(q)
        direct=e.read(q,query.predicate);observed=set(direct);previous=None;seen=set()
        for v in c.values:
            e.state()
            if type(v) is not TransitiveValue or type(v.object) is not str or type(v.status) is not str or type(v.rank_bound) is not int or v.object not in expect or previous is not None and v.object<=previous:raise _Refuse('invalid_root_output')
            previous=v.object;seen.add(v.object);l=c.root_cycle if v.object==q else links[v.object]
            if v.rank_bound!=l.rank_bound or v.status!=('observed' if v.object in observed else 'conditional_law'):raise _Refuse('root_output_status_or_rank_mismatch')
            if v.object in observed and (l.parent!=q or l.edge.law is not None or l.edge.role!=query.predicate):raise _Refuse('root_observed_receipt_not_preserved')
        e.charge(len(expect)+len(e.missing)*(1+len(e.missing).bit_length()))
        if expect!=seen or tuple(sorted(e.missing))!=c.missing_guards:raise _Refuse('incomplete_root_output_or_missing_guard')
        status='unknown' if not seen else 'fact' if seen<=observed else 'conditional_derived'
        if status!=c.status or status!=result.status:raise _Refuse('root_status_mismatch')
        return TransitiveSCCVerification(True,'independent_current_root_only_copy_cone_and_base_reachability',e.engine.work)
    except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return TransitiveSCCVerification(False,str(ex),e.engine.work)


def certified_transitive_copy_cone_read(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded root-cone total work required')
    r=transitive_copy_cone_read(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget=catalog_budget)
    if not r.complete:return TransitiveCopyConeCertified(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_transitive_copy_cone(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    return TransitiveCopyConeCertified(r.status if v.ok else 'hypothesis',v.reason,r if v.ok else None,r.work,v.work,r.work+v.work,v.ok)


def expand_copy_cone_witness(result,target,*,total_work_units,budget=RecursiveBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded root-cone witness work required')
    if type(result) is not TransitiveCopyConeResult or result.complete is not True or result.root_relation_only is not True or result.lower_roles_equal_root_claimed is not False or result.hkb_support_qualified is not False or result.execution_permitted is not False or result.write_permitted is not False or type(result.compact) is not TransitiveSCCResult:return ExpandedTransitiveWitness(target,(),0,False,'complete_root_cone_required')
    # Structural convenience only. The existing compact expansion's copy
    # conversions only need all inbound routes and the binary body's root
    # SCC outbound routes; no conversion from root to an arbitrary lower
    # role is possible or attempted.
    return expand_transitive_witness(result.compact,target,total_work_units=total_work_units,budget=budget)


def verify_expanded_copy_cone_witness(binding,world,laws,result,expanded,*,pin,query,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent actual current ordered proof replay for root target only;
    witness-only, not completeness. No lower-role output promotion."""
    e=_Cone(binding,world,pin,query,laws,budget,catalog_budget)
    try:
        if type(result) is not TransitiveCopyConeResult or result.complete is not True or result.pin!=pin or result.query!=query or result.root_relation_only is not True or result.lower_roles_equal_root_claimed is not False or type(result.compact) is not TransitiveSCCResult or type(expanded) is not ExpandedTransitiveWitness or expanded.complete is not True or expanded.execution_permitted is not False or expanded.write_permitted is not False or expanded.hkb_support_qualified is not False or type(expanded.nodes) is not tuple or not 1<=len(expanded.nodes)<=budget.max_values:raise _Refuse('invalid_current_root_cone_witness')
        c=result.compact;_shape_guard(c.shape,budget,e.charge);e.preflight()
        if e.shape!=c.shape or c.pin!=pin or c.query!=query or c.complete is not True or c.execution_permitted is not False or c.write_permitted is not False or c.hkb_support_qualified is not False or type(c.values) is not tuple or len(c.values)>budget.max_values or type(expanded.target) is not str:raise _Refuse('root_cone_shape_or_target_mismatch')
        root=tuple(r for r,_ in e.shape.from_representative);e.charge(len(e.shape.roles)+len(root))
        if result.root_copy_scc!=root or result.inbound_roles!=e.shape.roles or result.lower_roles!=tuple(r for r in e.shape.roles if r not in root):raise _Refuse('incorrect_root_lower_scope_partition')
        e.charge(len(c.values));v=next((x for x in c.values if x.object==expanded.target),None)
        if v is None or type(v) is not TransitiveValue:raise _Refuse('target_unavailable')
        for i,n in enumerate(expanded.nodes):
            if type(n) is not RankedNode or type(n.id) is not int or n.id!=i or type(n.claim) is not Claim or type(n.rank) is not int or not 0<=n.rank<=budget.max_rank or type(n.children) is not tuple or len(n.children)>4 or type(n.receipts) is not tuple or len(n.receipts)>budget.max_rows:raise _Refuse('invalid_ranked_node')
            e.state(1+len(n.children)+len(n.receipts));a=n.claim
            if not all(type(x) is str for x in (a.subject,a.predicate,a.object,n.kind)) or n.law is not None and type(n.law) is not str:raise _Refuse('invalid_ranked_fields')
            if n.kind=='observed':
                _receipts_shape(n.receipts,budget,e.charge)
                if n.rank!=0 or n.law is not None or n.children or n.guard is not None or e.read(a.subject,a.predicate).get(a.object)!=n.receipts:raise _Refuse('actual_source_receipt_mismatch')
                continue
            if n.kind!='conditional_law':raise _Refuse('invalid_node_kind')
            l=e.actual_laws.get(n.law)
            if l is None or l.head!=a.predicate or n.receipts or len(l.path)!=len(n.children):raise _Refuse('current_law_mismatch')
            e.world.check(l,a.subject);u=a.subject;ranks=[]
            for p,j in zip(l.path,n.children):
                if type(j) is not int or not 0<=j<i:raise _Refuse('invalid_ordered_child')
                x=expanded.nodes[j]
                if x.claim.subject!=u or x.claim.predicate!=p:raise _Refuse('ordered_child_type_mismatch')
                u=x.claim.object;ranks.append(x.rank)
            if u!=a.object:raise _Refuse('endpoint_mismatch')
            if l.guard:
                j=n.guard
                if type(j) is not int or not 0<=j<i:raise _Refuse('invalid_guard_child')
                g=expanded.nodes[j]
                if g.kind!='observed' or g.claim!=Claim(a.subject,*l.guard):raise _Refuse('guard_mismatch')
                ranks.append(g.rank)
            elif n.guard is not None:raise _Refuse('unexpected_guard')
            if n.rank!=1+max(ranks):raise _Refuse('exact_rank_mismatch')
        root=expanded.nodes[-1];todo=[root.id];seen=set()
        while todo:
            i=todo.pop();e.charge()
            if i in seen:continue
            seen.add(i);n=expanded.nodes[i];e.charge(len(n.children)+int(n.guard is not None));todo.extend(n.children)
            if n.guard is not None:todo.append(n.guard)
        if len(seen)!=len(expanded.nodes) or root.claim!=Claim(query.subject,query.predicate,expanded.target) or root.rank>v.rank_bound or (root.kind=='observed')!=(v.status=='observed'):raise _Refuse('root_claim_or_rank_mismatch')
        return TransitiveSCCVerification(True,'independent_current_root_cone_ordered_witness_only',e.engine.work)
    except (_Ineligible,_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError,IndexError) as ex:return TransitiveSCCVerification(False,str(ex),e.engine.work)
