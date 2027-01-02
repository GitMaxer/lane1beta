"""Explicit query-local single-intensional non-tail positive recursion.

Prefix demands depend only on actual extensional observations and observed
root guards. A local child-to-parent dependency transfers grounded endpoint
increments through actual suffixes. No global reverse index, second memory,
negative evidence, general context-free or empirical qualification claim.
"""
from collections import defaultdict,deque
from dataclasses import replace
from .recursive_reasoning import (RecursiveBudget,RecursiveResult,CertifiedRecursiveRead,
    _Engine,_Stop,_Refuse,verify_recursive)
from .proofs import Query,MAX_WORK
from .law_catalog import CatalogBudget

class _Ineligible(Exception):pass

class _Central(_Engine):
    def __init__(self,*args,share=True,**kw):
        super().__init__(*args,**kw);self.share=share;self.productions={};self.local_subs=defaultdict(list);self.todo=deque();self.path_cache={};self.path_items=0;self.advanced=set()
    def tick(self,n=1):
        self.charge(n)
        if n>self.b.max_states-self.states:raise _Stop('state_limit')
        self.states+=n
    def preflight(self):
        super().preflight();heads={h for h,ls in self.byhead.items() if ls};central=False
        self.charge(len(self.byhead))
        if self.q.predicate not in heads:raise _Ineligible('no_intensional_query')
        for h,ls in self.byhead.items():
            plans=[]
            for law in ls:
                self.charge(1+len(law.path));positions=[i for i,p in enumerate(law.path) if p in heads]
                if len(positions)>1:raise _Ineligible('multiple_intensional_body_roles')
                if any(self.role(p).functional for p in law.path):raise _Ineligible('functional_path_role')
                if positions:
                    j=positions[0];sub=law.path[j];pre=law.path[:j];suf=law.path[j+1:]
                    if pre and suf and h in self.cycles and sub in self.cycles:central=True
                else:pre=law.path;sub=None;suf=()
                plans.append((law,pre,sub,suf))
            self.productions[h]=tuple(plans)
        if not central:raise _Ineligible('no_central_recursive_rule')
    def ext(self,key):
        self.charge()
        if key not in self.table:
            if len(self.table)>=self.b.max_demands:raise _Stop('demand_limit')
            self.table[key]=dict(self.obs(key))
        return self.table[key]
    def paths(self,a,roles):
        self.charge(1+len(roles));key=(a,roles)
        if self.share and key in self.path_cache:return self.path_cache[key]
        frontier={a:()}
        for p in roles:
            nxt={}
            for u,children in frontier.items():
                for v,i in self.ext((u,p)).items():
                    self.tick()
                    if v not in nxt:
                        if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                        self.charge(len(children)+1);nxt[v]=children+(i,)
            frontier=nxt
            if not frontier:break
        if self.share:
            # Charge complete cache storage and bound retained endpoint/path data.
            n=1+sum(1+len(c) for c in frontier.values());self.charge(n)
            if n>self.b.max_states-self.path_items:raise _Stop('path_cache_limit')
            self.path_items+=n;self.path_cache[key]=frontier
        return frontier
    def discover(self):
        root=(self.q.subject,self.q.predicate);pending=deque([root]);seen={root}
        while pending:
            key=pending.popleft();self.tick();self.ext(key)
            a,p=key
            for law,pre,sub,suf in self.productions[p]:
                self.tick(1+len(law.path)+int(law.guard is not None));self.world.check(law,a);g=None
                if law.guard:
                    gp,gv=law.guard;vs=self.obs((a,gp))
                    if not vs:self.missing.add((a,gp))
                    if gv not in vs:continue
                    g=vs[gv]
                for u,children in self.paths(a,pre).items():
                    self.tick()
                    if sub is None:self.insert(key,u,law,children,g);continue
                    child=(u,sub);self.charge(1+len(children));self.local_subs[child].append((key,law,g,children,suf))
                    if child not in seen:
                        if len(seen)>=self.b.max_demands:raise _Stop('demand_limit')
                        seen.add(child);pending.append(child)
        # Every initial observed or terminal-ground endpoint is scheduled once
        # after all demanded child-to-parent links are established.
        for key in sorted(seen):
            self.charge(1+len(seen).bit_length())
            self.tick(len(self.table[key]))
            self.todo.extend((key,v,i) for v,i in self.table[key].items())
    def evaluate(self):
        self.discover()
        while self.todo:
            self.tick();child,u,i=self.todo.popleft()
            for key,law,g,pre,suf in self.local_subs[child]:
                self.tick();advance=(key,law.key,u)
                if advance in self.advanced:continue
                self.tick();self.advanced.add(advance)
                for v,post in self.paths(u,suf).items():
                    self.tick();self.charge(len(pre)+len(post)+1)
                    if self.insert(key,v,law,pre+(i,)+post,g):self.todo.append((key,v,self.table[key][v]))
    def run(self):
        status='refused';reason='';values=();complete=False
        try:
            self.preflight();self.evaluate();vs=self.table[self.q.subject,self.q.predicate]
            self.charge(len(vs)*(1+len(vs).bit_length())+len(self.missing)*(1+len(self.missing).bit_length())+len(self.table)*(1+len(self.table).bit_length()));values=tuple(sorted(vs.items()));complete=True
            status='unknown' if not values else 'fact' if all(self.nodes[i].rank==0 for _,i in values) else 'conditional_derived';reason='central_linear_current_grounded_fixed_point'
        except _Ineligible as e:status='ineligible';reason=str(e)
        except _Stop as e:status='hypothesis';reason=str(e)
        except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';reason=str(e)
        return RecursiveResult(status,reason,self.q,self.pin,tuple(self.selected),self.cycles,values,tuple(self.nodes) if complete else (),tuple(sorted(self.missing)),tuple(sorted(self.table)) if complete else (),self.work,self.catalog_work,self.rows,len(self.table),self.states,0,complete,self.method)

def certified_central_linear_read(binding,world,pin,query,laws,*,method,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget()):
    """Independent existing complete current ranked generic certificate."""
    if type(method) is not str or method not in ('shared','scalar'):raise ValueError('explicit central method required')
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid total work cap')
    if type(query) is not Query or query.object is not None:raise ValueError('open typed query required')
    e=_Central(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),'central_'+method,catalog_budget,share=method=='shared')
    r=e.run()
    if not r.complete:return CertifiedRecursiveRead(r.status,r.reason,None,r.work,0,r.work,False)
    v=verify_recursive(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,completeness=True,completeness_mode='closure')
    if not v.ok:return CertifiedRecursiveRead('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return CertifiedRecursiveRead(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)
