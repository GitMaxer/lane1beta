"""One-shot typed right-linear current prefix trie.

Static grammar trie compiled from ALL admitted productions. Observed guards
qualify every production separately before traversing its enabled trie.
Shared frontier evaluated once per prefix per current product state, no
cross-state/epoch memo, no additional HKB storage. Output remains the existing
RegularResult with actual ordered source receipts and rooted rank.
"""
from collections import deque
from dataclasses import replace
from .regular_recursive import (_Regular,RegularCertified,ProductState,ProductLink,
                                 RegularValue,ObservedHop,verify_regular)
from .recursive_reasoning import RecursiveBudget,_Stop
from .law_catalog import CatalogBudget
from .proofs import MAX_WORK

class _Trie:
    __slots__=('mask','children','leaves')
    def __init__(self):self.mask=0;self.children={};self.leaves=[]

class _TrieRegular(_Regular):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.tries={}
    def preflight(self):
        super().preflight()
        for h,ps in self.by.items():
            root=_Trie()
            for i,p in enumerate(ps):
                bit=1<<i;root.mask|=bit;node=root;self.charge(2)
                for role in p.prefix:
                    self.charge()
                    if role not in node.children:node.children[role]=_Trie()
                    node=node.children[role];node.mask|=bit
                node.leaves.append(i)
            self.tries[h]=root
    def evaluate(self):
        root=ProductState(self.q.subject,self.q.predicate);self.add_link(ProductLink(root,None,0));todo=deque([root])
        while todo:
            x=todo.popleft();self.state();depth=self.tree[x].depth
            for v,rs in self.read(x.subject,x.predicate).items():
                self.state()
                if v not in self.out:self.add_value(RegularValue(v,'observed' if x==root else 'conditional_law',x,depth,observed_receipts=rs))
            ps=self.by[x.predicate];active={};mask=0
            # Every current guard (incl missing and conflicts) is checked.
            for i,p in enumerate(ps):
                enabled,g=self.guard(x.subject,p)
                if enabled:active[i]=g;mask|=1<<i
            def walk(node,front):
                # Depth <=4 (admitted Law.path length), no retained global cache.
                for i in node.leaves:
                    self.charge()
                    if i not in active:continue
                    p=ps[i];g=active[i]
                    for v,hops in front.items():
                        self.state()
                        if p.tail is None:
                            if v not in self.out:self.add_value(RegularValue(v,'conditional_law',x,depth+1,p.key,hops,g))
                        else:
                            dest=ProductState(v,p.tail)
                            if dest not in self.tree:self.add_link(ProductLink(dest,x,depth+1,p.key,hops,g));todo.append(dest)
                for role,child in node.children.items():
                    self.charge()
                    if not (child.mask&mask):continue
                    nxt={}
                    for u,prior in front.items():
                        for v,rs in self.read(u,role).items():
                            self.state()
                            if v not in nxt:
                                if len(nxt)>=self.b.max_values:raise _Stop('frontier_limit')
                                self.charge(len(prior)+1);nxt[v]=prior+(ObservedHop(u,role,v,rs),)
                    if nxt:walk(child,nxt)
            if mask:walk(self.tries[x.predicate],{x.subject:()})

def certified_trie_regular(binding,world,pin,query,laws,*,total_work_units,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),shared_verify=True):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(shared_verify) is not bool:raise ValueError('bounded trie mode required')
    e=_TrieRegular(binding,world,pin,query,laws,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)),catalog_budget)
    r=e.run()
    if not r.complete:return RegularCertified(r.status,r.reason,None,r.work,0,r.work,False)
    if shared_verify:
        from .regular_trie_verify import verify_trie_regular
        verify=verify_trie_regular
    else:verify=verify_regular
    v=verify(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-r.work,budget.max_work_units)),catalog_budget=catalog_budget)
    if not v.ok:return RegularCertified('hypothesis',v.reason,None,r.work,v.work,r.work+v.work,False)
    return RegularCertified(r.status,v.reason,r,r.work,v.work,r.work+v.work,True)
