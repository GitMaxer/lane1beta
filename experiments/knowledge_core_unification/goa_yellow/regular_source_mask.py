"""Exact fixed-fit positive regular grammar source-mask existential operator.

Same-call only: consumes two independent exact current demand-slot indices
already qualified by strict unfiltered recursive closure; no external cache
or authority input. All selected declarations must be uniformly fitted,
right-linear or left-linear over derived roles, with at most one nonterminal
per path, and observed-only guards. Pairwise source diagnostic is ineligible.
Under a fixed allowed head group and common Law.sources, current body facts
outside caller/head/common-fit mask are interchangeable at one typed endpoint.
Target root observed claim remains an actual head candidate but is not a seed.
Producer rooted graph reachability constructs ranked current proof;
independent opposite-direction reachability checks complete target existence
including all current observed/terminal alternatives and negatives.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from .nested_source_cuts import _Limit,_Refuse

@dataclass(frozen=True)
class Production:
    law:object
    prefix:tuple[str,...]
    nonterminal:str|None
    suffix:tuple[str,...]

@dataclass(frozen=True)
class Grammar:
    orientation:str
    nonterminals:tuple[str,...]
    productions:tuple[Production,...]

def admit(slots,root,*,pairwise=False):
    """Exact syntax admission across all current selected declarations.
    No pre-prune of guards or competitors."""
    m=slots.m;laws=slots.laws;m.charge(1+len(laws))
    if pairwise or not laws:return None
    nts={l.head for l in laws};common=slots.fit[laws[0].key]
    if root[1] not in nts:return None
    right=left=True;parts=[]
    for law in laws:
        m.charge(1+len(law.path)+len(law.sources))
        if slots.fit[law.key]!=common:return None
        positions=[i for i,p in enumerate(law.path) if p in nts]
        if len(positions)>1:return None
        if not positions:parts.append((law,law.path,None,()));continue
        pos=positions[0];right&=pos==len(law.path)-1;left&=pos==0
        parts.append((law,law.path[:pos],law.path[pos],law.path[pos+1:]))
    if not right and not left:return None
    orientation='right' if right else 'left'
    return Grammar(orientation,m.sort(nts),tuple(Production(*p) for p in parts))

class _StateMeter:
    def __init__(self,s):self.s=s;self.m=s.m;self.n=0
    def add(self,n=1):
        self.m.charge(n)
        if self.n+n>self.s.b.max_states:raise _Limit('regular_source_state_limit')
        self.n+=n

def _guard(s,a,law,blocked):
    if law.guard is None:return True,None
    p,v=law.guard;rs=s.rows.get((a,p))
    if rs is None:raise _Refuse('regular_source_missing_guard_slot')
    for obj,r in rs:
        s.m.charge(s.words)
        if obj==v and not s.bits[r.source]&blocked:return True,r
    return False,None

def _walk(s,a,path,blocked,steps):
    """Producer exact typed local prefix/suffix, one receipt path per endpoint."""
    front={a:()}
    for p in path:
        nxt={}
        for obj,hops in front.items():
            rs=s.rows.get((obj,p));s.m.charge()
            if rs is None:raise _Refuse('regular_source_missing_path_demand')
            for v,r in rs:
                s.m.charge(s.words)
                if not s.bits[r.source]&blocked and v not in nxt:
                    steps.add();nxt[v]=(*hops,(obj,p,v,r))
        front=nxt
        if not front:break
    return front

def _ends(s,a,path,blocked,steps):
    """Independent set-only extensional endpoints; no producer path pointers."""
    front={a}
    for p in path:
        nxt=set()
        for obj in front:
            rs=s.rows.get((obj,p));s.m.charge()
            if rs is None:raise _Refuse('regular_source_missing_independent_demand')
            for v,r in rs:
                s.m.charge(s.words)
                if not s.bits[r.source]&blocked and v not in nxt:steps.add();nxt.add(v)
        front=nxt
        if not front:break
    return front

class _Witness:
    """Only one actual grounded proof is constructed; rank verifier is reused."""
    def __init__(self,s,block,forbidden):
        self.s,self.b,self.block,self.forbidden=s,s.b,block,forbidden;self.pair=False;self.nodes=[]
    def observed(self,hop):
        from .recursive_source_cuts import SourceRank
        a,p,v,r=hop
        if (a,p,v)==self.forbidden:raise _Refuse('regular_source_target_seed')
        if len(self.nodes)>=self.b.max_nodes:raise _Limit('regular_source_node_limit')
        self.s.m.charge(2+self.s.words);i=len(self.nodes)
        self.nodes.append(SourceRank(a,p,v,0,'observed',self.s.bits[r.source],0,r))
        return i
    def application(self,a,law,children,guard):
        from .recursive_source_cuts import SourceRank
        if not children:raise _Refuse('regular_source_empty_law')
        fit=self.s.fit[law.key];leaf=0;rank=0
        if guard is not None:leaf|=self.s.bits[guard.source]
        for j in children:
            self.s.m.charge(3*self.s.words);n=self.nodes[j];leaf|=n.leaf;fit|=n.fit;rank=max(rank,n.rank)
        if leaf&fit or (leaf|fit)&self.block:raise _Refuse('regular_source_mask_mismatch')
        rank+=1
        if rank>self.b.max_rank or len(self.nodes)>=self.b.max_nodes:raise _Limit('regular_source_rank_limit')
        i=len(self.nodes);self.s.m.charge(1+len(children)+int(guard is not None));self.nodes.append(SourceRank(a,law.head,self.nodes[children[-1]].object,rank,'conditional',leaf,fit,law=law.key,children=tuple(children),guard=guard));return i
    def terminal(self,a,p,target,descriptor):
        kind,data=descriptor
        if kind=='observed':return self.observed((a,p,target,data))
        law,hops,guard=data;return self.application(a,law,tuple(self.observed(h) for h in hops),guard)

def _by(grammar,s):
    by=defaultdict(list)
    for p in grammar.productions:s.m.charge();by[p.law.head].append(p)
    return by

def _observed_target(s,key,target,blocked,forbidden):
    if (*key,target)==forbidden:return None
    rs=s.rows.get(key)
    if rs is None:raise _Refuse('regular_source_missing_seed_slot')
    for v,r in rs:
        s.m.charge(s.words)
        if v==target and not s.bits[r.source]&blocked:return r
    return None

def _right_producer(s,grammar,root,target,blocked,forbidden,steps):
    by=_by(grammar,s);parent={root:None};queue=deque((root,));steps.add()
    while queue:
        key=queue.popleft();a,p=key;steps.add()
        r=_observed_target(s,key,target,blocked,forbidden)
        if r is not None:return key,('observed',r),parent
        for pr in by[p]:
            s.m.charge();ok,g=_guard(s,a,pr.law,blocked)
            if not ok:continue
            front=_walk(s,a,pr.prefix,blocked,steps)
            if pr.nonterminal is None:
                if target in front:return key,('law',(pr.law,front[target],g)),parent
            else:
                for x,hops in front.items():
                    child=x,pr.nonterminal;s.m.charge()
                    if child not in s.demands:raise _Refuse('regular_source_missing_product_demand')
                    if child not in parent:steps.add();parent[child]=(key,pr.law,hops,g);queue.append(child)
    return None,None,parent

def _right_independent(s,grammar,root,target,blocked,forbidden,steps):
    nts=set(grammar.nonterminals);by=_by(grammar,s);reverse=defaultdict(set);accept=set()
    # Entire *query-local unfiltered* product demand set, not producer tree.
    for key in s.m.sort(s.demands):
        a,p=key
        if p not in nts:continue
        steps.add()
        rs=s.rows[key];s.m.charge(len(rs)*s.words)
        if (*key,target)!=forbidden and any(v==target and not s.bits[r.source]&blocked for v,r in rs) and key not in accept:steps.add();accept.add(key)
        for pr in by[p]:
            ok,_=_guard(s,a,pr.law,blocked)
            if not ok:continue
            front=_ends(s,a,pr.prefix,blocked,steps)
            if pr.nonterminal is None:
                if target in front and key not in accept:steps.add();accept.add(key)
            else:
                for x in front:
                    child=(x,pr.nonterminal);s.m.charge()
                    if child not in s.demands:raise _Refuse('regular_source_independent_missing_product_demand')
                    if key not in reverse[child]:steps.add();reverse[child].add(key)
    queue=deque(accept)
    while queue:
        key=queue.popleft();steps.add()
        for parent in reverse[key]:
            s.m.charge()
            if parent not in accept:steps.add();accept.add(parent);queue.append(parent)
    return root in accept

def _left_active(s,grammar,root,blocked):
    a,p=root;by=_by(grammar,s);roles={p};pending=deque((p,));active=defaultdict(list)
    while pending:
        h=pending.popleft();s.m.charge()
        if (a,h) not in s.demands:raise _Refuse('regular_source_missing_left_demand')
        for pr in by[h]:
            ok,g=_guard(s,a,pr.law,blocked)
            if not ok:continue
            active[h].append((pr,g))
            if pr.nonterminal is not None and pr.nonterminal not in roles:roles.add(pr.nonterminal);pending.append(pr.nonterminal)
    return active,roles

def _left_producer(s,grammar,root,target,blocked,forbidden,steps):
    a,p=root;active,roles=_left_active(s,grammar,root,blocked);parent={};queue=deque();deps=defaultdict(list)
    def add(state,descriptor):
        s.m.charge()
        if state not in parent:steps.add();parent[state]=descriptor;queue.append(state)
    for h in s.m.sort(roles):
        for v,r in s.rows[a,h]:
            s.m.charge(s.words)
            if (a,h,v)!=forbidden and not s.bits[r.source]&blocked:add((h,v),('observed',r))
        for pr,g in active[h]:
            s.m.charge()
            if pr.nonterminal is None:
                for v,hops in _walk(s,a,pr.prefix,blocked,steps).items():add((h,v),('law',(pr.law,hops,g)))
            else:deps[pr.nonterminal].append((h,pr,g))
    want=p,target
    while queue:
        role,obj=queue.popleft();steps.add()
        if (role,obj)==want:return want,parent
        for h,pr,g in deps[role]:
            for v,hops in _walk(s,obj,pr.suffix,blocked,steps).items():add((h,v),('step',((role,obj),pr.law,hops,g)))
    return None,parent

def _left_independent(s,grammar,root,target,blocked,forbidden,steps):
    a,p=root;nts=set(grammar.nonterminals);by=_by(grammar,s);seeds=set();reverse=defaultdict(set)
    # Opposite target-backward search over all actual unfiltered endpoint
    # candidates at the root subject. No producer's active/dependency table.
    for h in s.m.sort(nts):
        if (a,h) not in s.demands:continue
        for v,r in s.rows[a,h]:
            s.m.charge(s.words)
            if (a,h,v)!=forbidden and not s.bits[r.source]&blocked and (h,v) not in seeds:steps.add();seeds.add((h,v))
        for pr in by[h]:
            ok,_=_guard(s,a,pr.law,blocked)
            if not ok:continue
            if pr.nonterminal is None:
                for v in _ends(s,a,pr.prefix,blocked,steps):
                    if (h,v) not in seeds:steps.add();seeds.add((h,v))
            else:
                child=a,pr.nonterminal
                if child not in s.demands:raise _Refuse('regular_source_independent_missing_left_demand')
                for obj in s.endpoints[child]:
                    s.m.charge()
                    for v in _ends(s,obj,pr.suffix,blocked,steps):
                        child_state=(pr.nonterminal,obj)
                        if child_state not in reverse[h,v]:steps.add();reverse[h,v].add(child_state)
    want=p,target;seen={want};queue=deque((want,));steps.add()
    while queue:
        key=queue.popleft();steps.add()
        for child in reverse[key]:
            s.m.charge()
            if child not in seen:steps.add();seen.add(child);queue.append(child)
    s.m.charge(len(seeds));return bool(seeds&seen)

def qualify_head(s,independent,grammar,root,target,blocked,common_fit,head_bit):
    """One exact allowed-head current source-support existence qualification.

    blocked includes caller mask and candidate head group, *not* common fit;
    proof fit provenance remains actual. Leaf mask additionally excludes fit.
    Return witness footprint, number verified proof nodes, total graph states.
    """
    from .recursive_source_cuts import _verify_nodes
    leafblock=blocked|common_fit;s.m.charge(s.words)
    if common_fit&blocked:return (),0,0
    forbidden=(*root,target);ps=_StateMeter(s);ins=_StateMeter(independent)
    witness=_Witness(s,blocked,forbidden);node=None
    if grammar.orientation=='right':
        end,desc,parent=_right_producer(s,grammar,root,target,leafblock,forbidden,ps)
        exact=_right_independent(independent,grammar,root,target,leafblock,forbidden,ins)
        if (end is not None)!=exact:raise _Refuse('right_regular_source_closure_mismatch')
        if end is not None:
            node=witness.terminal(*end,target,desc);key=end
            while parent[key] is not None:
                s.m.charge();parent_key,law,hops,g=parent[key]
                children=tuple(witness.observed(h) for h in hops)+(node,)
                node=witness.application(parent_key[0],law,children,g);key=parent_key
    else:
        end,parent=_left_producer(s,grammar,root,target,leafblock,forbidden,ps)
        exact=_left_independent(independent,grammar,root,target,leafblock,forbidden,ins)
        if (end is not None)!=exact:raise _Refuse('left_regular_source_closure_mismatch')
        if end is not None:
            chain=[];key=end
            while parent[key][0]=='step':
                s.m.charge();prev,law,hops,g=parent[key][1];chain.append((law,hops,g));key=prev
            node=witness.terminal(root[0],key[0],key[1],parent[key])
            for law,hops,g in reversed(chain):
                children=(node,)+tuple(witness.observed(h) for h in hops)
                node=witness.application(root[0],law,children,g)
    if node is None:return (),0,ps.n+ins.n
    checked=_verify_nodes(witness,independent);n=witness.nodes[node]
    if (n.subject,n.predicate,n.object)!=(*root,target) or n.kind!='conditional':raise _Refuse('regular_source_root_not_conditional')
    return s.decode(n.leaf|n.fit|head_bit),checked,ps.n+ins.n
