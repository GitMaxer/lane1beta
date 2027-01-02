"""Same-call paid declaration admission reuse for exact logical orchestration.

One actual current caller-complete catalog issuance + bounded authorized
role dependency traversal; no caller-supplied catalog, selection, flag,
engine, proof or resume token. Independent final verifier receives original
complete laws and current pin. Prior flat/nested/diagnostic contracts unchanged.
"""
from collections import defaultdict,deque
from dataclasses import dataclass,replace
try:
    from .logical_orchestration import (LogicalTask,LogicalRead,Diagnostic,orchestrate,_fact,_flat,_nested,_questions,_Meter,_Stop as _RouteStop,_Invalid)
    from .law_catalog import CatalogBudget,LawSelection,issue_law_catalog,verify_selection_scan
    from .hkb_direct import HKBReadBinding,_binding_current
    from .proofs import MAX_WORK
    from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse,verify_recursive,_actual_local_types,_canonical_local_role
    from .recursive_portfolio import _PaidEngine,_classify,PortfolioRead
    from .regular_recursive import _Regular,verify_regular
    from .linear_recursive import _Linear,verify_linear
    from .left_regular import _Left,verify_left_regular
    from .repair_reasoning import certified_repair_analysis
except ImportError:
    from logical_orchestration import (LogicalTask,LogicalRead,Diagnostic,orchestrate,_fact,_flat,_nested,_questions,_Meter,_Stop as _RouteStop,_Invalid)
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogBudget,LawSelection,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.proofs import MAX_WORK
    from experiments.knowledge_core_unification.goa_yellow.recursive_reasoning import RecursiveBudget,_Stop,_Refuse,verify_recursive,_actual_local_types,_canonical_local_role
    from experiments.knowledge_core_unification.goa_yellow.recursive_portfolio import _PaidEngine,_classify,PortfolioRead
    from experiments.knowledge_core_unification.goa_yellow.regular_recursive import _Regular,verify_regular
    from experiments.knowledge_core_unification.goa_yellow.linear_recursive import _Linear,verify_linear
    from experiments.knowledge_core_unification.goa_yellow.left_regular import _Left,verify_left_regular
    from experiments.knowledge_core_unification.goa_yellow.repair_reasoning import certified_repair_analysis

_ISSUER=object()

@dataclass(frozen=True)
class _DeclarationWalk:
    status:str
    reason:str
    selection:object|None
    ordered:tuple
    by_head:tuple
    cycles:tuple
    work:int


def _walk(catalog,binding,world,task,cap,cb):
    """Use only same-call actual catalog's immutable canonical declarations.

    Preserve existing catalog max depth on acyclic portions even if a cycle
    exists. Exact SCC membership only computed when Kahn detects a cycle.
    Relevant law order follows original recursive engine's BFS, key-sorted
    per head, independent final verifier checks that order and SCC set.
    """
    p=task.pin;q=task.query;m=_Meter(min(cap,cb.max_work_units));ordered=[];by={};deps={}
    def finish(status,why,s=None,cycles=()):return _DeclarationWalk(status,why,s,tuple(ordered) if status=='cycle' else (),tuple(by.items()) if status=='cycle' else (),cycles,m.work)
    try:
        m.pay(8)
        if catalog._binding is not binding or catalog._world is not world or catalog.pin is not p or not _binding_current(binding) or world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version:raise _Invalid('foreign_or_stale_catalog')
        role_type,_=_actual_local_types(world);r=_canonical_local_role(world,q.predicate,role_type)
        if r is None or world.entities.get(q.subject)!=r.domain:raise _Invalid('ill_typed_query')
        pending=deque([q.predicate]);seen={q.predicate}
        while pending:
            h=pending.popleft();m.pay();decls=catalog._by_head.get(h,());by[h]=decls;deps[h]=[]
            if _canonical_local_role(world,h,role_type) is None:raise _Invalid('ill_typed_reachable_role')
            if len(decls)>cb.max_selected_laws-len(ordered):raise _RouteStop('selected_law_limit')
            for d in decls:
                m.pay(1+len(d.fit_versions));ordered.append(d)
                if any(world.scope_versions.get(s)!=v for s,v in d.fit_versions):raise _Invalid('stale_reachable_law')
                if d.guard is not None and _canonical_local_role(world,d.guard[0],role_type) is None:raise _Invalid('ill_typed_reachable_guard')
                for role in d.path:
                    m.pay();deps[h].append(role)
                    if _canonical_local_role(world,role,role_type) is None:raise _Invalid('ill_typed_reachable_path')
                    if role not in seen:
                        if len(seen)>=cb.max_dependency_roles:raise _RouteStop('dependency_role_limit')
                        seen.add(role);pending.append(role)
        # Same Kahn semantics as law_catalog._closure, including duplicate
        # body role occurrences for indegree and parent decrement.
        m.pay(len(seen));indeg={h:len(deps[h]) for h in seen};parents={}
        for h,ds in deps.items():
            for p0 in ds:m.pay();parents.setdefault(p0,[]).append(h)
        leaves=deque(h for h,n in indeg.items() if not n);m.pay(len(seen));depths={};depth=0;count=0
        while leaves:
            h=leaves.popleft();m.pay();count+=1;z=depths.setdefault(h,0);depth=max(depth,z)
            if z>cb.max_dependency_depth:raise _RouteStop('dependency_depth_limit')
            for a in parents.get(h,()):
                m.pay();depths[a]=max(depths.get(a,0),z+1);indeg[a]-=1
                if not indeg[a]:leaves.append(a)
        if count==len(seen):
            m.pay(len(ordered)*(1+len(ordered).bit_length())+len(seen)*(1+len(seen).bit_length()))
            s=LawSelection('selected','complete_authorized_dependency_closure',p,q.predicate,tuple(sorted(ordered,key=lambda d:d.key)),tuple(sorted(seen)),depth,m.work,True)
            return finish('acyclic','complete_authorized_dependency_closure',s)
        # Same original recursive exact SCC member reachability; don't treat
        # Kahn's unprocessed DAG dependents as recursive roles. Query-local
        # roles/edges only; no full catalog enumeration.
        m.pay(len(deps)*(1+len(deps).bit_length()));ds={h:set(xs) for h,xs in deps.items()};cycles=[]
        for h in sorted(ds):
            if not ds[h]:continue
            m.pay(len(ds[h])*(1+len(ds[h]).bit_length()));stack=list(sorted(ds[h]));visited=set()
            while stack:
                m.pay();r=stack.pop()
                if r==h:cycles.append(h);break
                if r not in visited:
                    visited.add(r);m.pay(len(ds[r])*(1+len(ds[r]).bit_length()));stack.extend(sorted(ds[r]-visited))
        if not cycles:raise _Invalid('cycle_classifier_mismatch')
        # Recursive engine's original restriction on all relevant derived
        # heads. Acyclic functional roles retain ordinary nested semantics.
        for h,decls in by.items():
            m.pay()
            if decls and _canonical_local_role(world,h,role_type).functional:raise _Invalid('functional_derived_role_unqualified')
        return finish('cycle','reachable_law_cycle',cycles=tuple(cycles))
    except _RouteStop as e:return finish('deferred',str(e))
    except (_Invalid,_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))

class _PrivateAdmittedEngine(_PaidEngine):
    """Never externally issued; created only in same-call current route.

    Constructor private marker does not authenticate hostile in-process code;
    it prevents accidental caller-supplied admission in public API.
    """
    def __init__(self,issuer,binding,world,task,rb,cb,walk):
        if issuer is not _ISSUER or walk.status!='cycle':raise ValueError('same-call internal cycle admission only')
        super().__init__(binding,world,task.pin,task.query,task.laws,rb,'delta',cb)
        self._internal_task=task;self._internal_walk=walk
    def preflight(self):
        self.charge(4)
        t=self._internal_task;p=t.pin
        if self.pin is not p or self.q is not t.query or self.laws is not t.laws or not _binding_current(self.binding) or self.world.version!=p.generation or self.world.scope_versions.get(p.context,'')!=p.scope_version:raise _Refuse('stale_same_call_admission')
        # Original _Engine.preflight initializes canonical local classes;
        # this private same-current declaration reuse bypasses that preflight.
        # Initialize them under the same already-paid trusted binding check.
        self.role_type,self.fact_type=_actual_local_types(self.world)
        role=self.role(self.q.predicate)
        if role is None or self.world.entities.get(self.q.subject)!=role.domain:raise _Refuse('ill_typed_query')
        if self._validated:return
        w=self._internal_walk
        # All declaration shape/schema validated by actual catalog issuance.
        # Relevant law materialization is charged, no copied observations.
        for h,ds in w.by_head:
            self.charge(1+len(ds))
            if self.role(h) is None:raise _Refuse('ill_typed_reachable_role')
            if not ds:continue
            self.byhead[h]=[]
            for d in ds:
                self.charge(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None))
                if d.guard is not None and self.role(d.guard[0]) is None:raise _Refuse('ill_typed_reachable_guard')
                if any(self.role(p) is None for p in d.path):raise _Refuse('ill_typed_reachable_path')
                self.byhead[h].append(d.materialize(self.binding.law_type))
        self.charge(len(w.ordered)+len(w.cycles));self.selected=[d.key for d in w.ordered];self.cycles=w.cycles
        self._validated=True


def _run_recursive(binding,world,task,walk,cap,cb):
    rb=replace(RecursiveBudget(),max_work_units=min(cap,RecursiveBudget().max_work_units));e=_PrivateAdmittedEngine(_ISSUER,binding,world,task,rb,cb,walk)
    p=task.pin;q=task.query;laws=task.laws;adm=_classify(e);op=adm.preferred;fallback=None
    def result(status,why,r=None,verify=0,complete=False):return PortfolioRead(status,why,adm,op,r,e.work,verify,e.work+verify,complete,fallback)
    if adm.status!='admitted':return result('hypothesis' if adm.status=='deferred' else 'refused',adm.reason)
    try:e.charge()
    except _Stop as ex:return result('hypothesis',str(ex))
    if op=='generic':r=e.run()
    else:
        if op=='narrow':s=_Linear(binding,world,p,q,laws,rb,cb)
        elif op=='left_global':s=_Left(binding,world,p,q,laws,rb,cb,global_suffix=True)
        elif op=='right_regular':s=_Regular(binding,world,p,q,laws,rb,cb)
        else:raise AssertionError('unexpected exact operator')
        s.engine=e;r=s.run()
        if r.status=='ineligible':
            fallback=r.reason;op='generic'
            try:e.charge()
            except _Stop as ex:return result('hypothesis',str(ex))
            r=e.run()
    if not r.complete:return result(r.status,r.reason)
    # Full independent original verifier retains exact catalog pin, complete
    # original caller declarations and current Map, not reduced cached list.
    vb=replace(rb,max_work_units=min(cap-e.work,RecursiveBudget().max_work_units));kw={'pin':p,'query':q,'budget':vb,'catalog_budget':cb}
    if op=='narrow':v=verify_linear(binding,world,laws,r,**kw)
    elif op=='left_global':v=verify_left_regular(binding,world,laws,r,**kw)
    elif op=='right_regular':v=verify_regular(binding,world,laws,r,**kw)
    else:v=verify_recursive(binding,world,laws,r,**kw,completeness_mode='closure')
    if not v.ok:return result('hypothesis',v.reason,verify=v.work)
    return result(r.status,v.reason,r,v.work,True)


def orchestrate_reused(binding,world,task,*,budget):
    """One public same-call route; caller cannot inject internal authority."""
    if type(budget) is not int or not 0<=budget<=MAX_WORK or type(task) is not LogicalTask:raise ValueError('bounded logical intent required')
    if task.intent=='observed_fact_only':return orchestrate(binding,world,task,budget=budget)
    p=task.pin;q=task.query;ad=work=diag_work=0;diag=None;operator='none';primary=None
    def finish(status,why,vals=(),cert=None):
        out=LogicalRead(task.intent,status,why,operator,vals,cert,cert is not None,diag,ad,work,diag_work,budget)
        if out.work>budget:raise AssertionError('same-call pooled budget exceeded')
        return out
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type or p.generation!=world.version or p.scope_version!=world.scope_versions.get(p.context,''):return finish('unqualified','foreign_or_stale_snapshot')
    cb=CatalogBudget();issue=issue_law_catalog(binding,world,task.laws,p,replace(cb,max_work_units=min(cb.max_work_units,budget)));ad+=issue.work_units
    if issue.catalog is None:return finish('unqualified',issue.reason)
    catalog=issue.catalog;walk=_walk(catalog,binding,world,task,budget-ad,cb);ad+=walk.work
    if walk.status=='cycle':
        operator='recursive';r=_run_recursive(binding,world,task,walk,budget-ad,cb);work=r.work
        if not r.complete or r.result is None:return finish('unqualified',r.reason)
        x=r.result;fee=1+len(x.values)*(1+len(x.values).bit_length())
        if fee>budget-ad-work:return finish('unqualified','output_materialization_budget')
        work+=fee
        vals=tuple(sorted((v,'observed' if x.nodes[i].kind=='observed' else 'conditional') for v,i in x.values)) if r.operator=='generic' else tuple(sorted((v.object,'observed' if v.status=='observed' else 'conditional') for v in x.values))
        status,why,primary=x.status,'independent_recursive_portfolio_samecall_declarations',r
    elif walk.status=='acyclic':
        selection=walk.selection
        if not selection.declarations:
            # Independent raw fact verifier itself authenticates full original
            # catalog and empty competing-head inventory. No second redundant
            # raw selection scan or empty-materialization pass needed.
            operator='observation';status,why,vals,primary,work=_fact(binding,world,task,catalog,budget-ad,True)
        else:
            v=verify_selection_scan(binding,world,task.laws,p,selection,expected_predicate=q.predicate,budget=replace(cb,max_work_units=min(cb.max_work_units,budget-ad)));ad+=v.work_units
            if not v.ok:return finish('unqualified','catalog_selection:'+v.reason)
            fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations)+len(selection.dependency_roles)
            if fee>budget-ad:return finish('unqualified','catalog_materialization_budget')
            ad+=fee;selected=selection.materialize(binding)
            flat=selection.dependency_depth<=1 and all(l.head==q.predicate and (l.guard is None or l.guard[0]!=q.predicate) for l in selected)
            if flat:operator='flat';status,why,vals,primary,work=_flat(binding,world,task,selection,selected,budget-ad)
            else:operator='nested';status,why,vals,primary,work=_nested(world,task,selection,selected,budget-ad)
    else:return finish('unqualified',walk.reason)
    if primary is None:return finish(status,why)
    if world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version:return finish('unqualified','snapshot_changed')
    room=budget-ad-work
    if room>0:
        if status=='conflict' and task.diagnostics in ('conflict','both'):
            r=certified_repair_analysis(binding,world,p,q,task.laws,total_work_units=room,shared=True,indexed=True,completeness_mode='partition')
            diag=Diagnostic('local_repair_hypotheses','qualified' if r.complete else 'deferred',r.reason,r if r.complete else None,r.work)
        elif status=='unknown' and task.diagnostics in ('unknown','both'):diag=_questions(world,task,primary,operator,room)
    if diag is not None:diag_work=diag.work
    if world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version:
        diag=None;return finish('unqualified','snapshot_changed_after_diagnostic')
    return finish(status,why,vals,primary)
