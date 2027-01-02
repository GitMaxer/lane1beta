"""Single-current-query exact shared extensional prefix operator.

Only enabled productions are traversed. Shared path prefixes are structural
declarations, with a bounded current product-state local cache of complete
frontiers and one actual ordered witness per endpoint. There is no cross-query
or cross-generation cache. Every result receives the independent current
rooted-rank and complete transition-closure verifier.
"""
from collections import Counter,deque
from dataclasses import replace
from .regular_recursive import (_Regular,RegularCertified,ProductState,ProductLink,
                                 RegularValue,ObservedHop,verify_regular)
from .recursive_reasoning import RecursiveBudget,_Stop
from .law_catalog import CatalogBudget
from .proofs import MAX_WORK

class _PrefixRegular(_Regular):
    def __init__(self,*a,max_prefix_entries=4096,query_wide=False,min_shared_prefix=1,**kw):
        super().__init__(*a,**kw)
        self.max_prefix_entries=max_prefix_entries;self.shared={};self.local={};self.local_entries=0;self.hits=0;self.query_wide=query_wide;self.min_shared_prefix=min_shared_prefix;self.shared_paths={}
    def preflight(self):
        super().preflight()
        # Static grammar preflight: count potentially shared extensional
        # prefixes within a given head domain. No guard inference.
        counts_by_domain={}
        for h,ps in self.by.items():
            counts=counts_by_domain.setdefault(self.world.schema[h].domain,Counter()) if self.query_wide else Counter()
            for p in ps:
                self.charge(1+len(p.prefix))
                for i in range(1,len(p.prefix)+1):
                    counts[p.prefix[:i]]+=1
            if not self.query_wide:
                self.charge(len(counts));self.shared[h]=frozenset(k for k,n in counts.items() if n>1 and len(k)>=self.min_shared_prefix)
        if self.query_wide:
            by_domain={}
            for d,counts in counts_by_domain.items():
                self.charge(len(counts));by_domain[d]=frozenset(k for k,n in counts.items() if n>1 and len(k)>=self.min_shared_prefix)
            for h in self.by:
                self.charge();self.shared[h]=by_domain[self.world.schema[h].domain]
        if self.min_shared_prefix>1:
            for h,ps in self.by.items():
                eligible=set()
                for p in ps:
                    self.charge(1+len(p.prefix))
                    if any(p.prefix[:i] in self.shared[h] for i in range(self.min_shared_prefix,len(p.prefix)+1)):
                        eligible.add(p.prefix)
                self.shared_paths[h]=eligible
    def paths_shared(self,a,path,shared):
        if not path or not shared:return super().paths(a,path)
        front={a:()}
        # Reuse deepest complete already computed prefix.
        start=0
        for i in range(len(path),0,-1):
            self.charge()
            key=(a,path[:i]) if self.query_wide else path[:i]
            if key in self.local:
                front=self.local[key];start=i;self.hits+=1;break
        for i in range(start,len(path)):
            pred=path[i];nxt={}
            for u,prior in front.items():
                for v,rs in self.read(u,pred).items():
                    self.state()
                    if v not in nxt:
                        if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                        self.charge(len(prior)+1)
                        nxt[v]=prior+(ObservedHop(u,pred,v,rs),)
            front=nxt;key=path[:i+1];self.charge()
            if key in shared:
                n=1+len(front);self.charge(n)
                if n<=self.max_prefix_entries-self.local_entries:
                    self.local[(a,key) if self.query_wide else key]=front;self.local_entries+=n
            if not front:break
        return front
    def evaluate(self):
        root=ProductState(self.q.subject,self.q.predicate);self.add_link(ProductLink(root,None,0));todo=deque([root])
        while todo:
            x=todo.popleft();self.state();depth=self.tree[x].depth
            if not self.query_wide:self.local={};self.local_entries=0
            shared=self.shared[x.predicate]
            for v,rs in self.read(x.subject,x.predicate).items():
                self.state()
                if v not in self.out:self.add_value(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            for p in self.by[x.predicate]:
                active,g=self.guard(x.subject,p)
                if not active:continue
                relevant=shared if self.min_shared_prefix==1 or p.prefix in self.shared_paths[x.predicate] else ()
                for v,hops in self.paths_shared(x.subject,p.prefix,relevant).items():
                    self.state()
                    if p.tail is None:
                        if v not in self.out:self.add_value(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                    else:
                        dest=ProductState(v,p.tail)
                        if dest not in self.tree:self.add_link(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)
        self.local={};self.local_entries=0

def certified_prefix_regular(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),max_prefix_entries=4096,shared_verify=False,query_wide=False,min_shared_prefix=1):
    if type(min_shared_prefix) is not int or not 1<=min_shared_prefix<=4 or type(query_wide) is not bool or type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(max_prefix_entries) is not int or not 0<=max_prefix_entries<=65536 or type(shared_verify) is not bool:raise ValueError('bounded prefix mode required')
    e=_PrefixRegular(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget,max_prefix_entries=max_prefix_entries,query_wide=query_wide,min_shared_prefix=min_shared_prefix)
    r=e.run()
    if not r.complete:return RegularCertified(r.status,r.reason,None,r.work,0,r.work,False)
    if shared_verify:
        from .regular_prefix_verify import verify_prefix_regular
        verify=verify_prefix_regular
    else:verify=verify_regular
    extra={"query_wide":query_wide,"max_prefix_entries":max_prefix_entries,"min_shared_prefix":min_shared_prefix} if shared_verify and (query_wide or min_shared_prefix>1) else {}
    v=verify(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget,**extra)
    if not v.ok:return RegularCertified('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return RegularCertified(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)
