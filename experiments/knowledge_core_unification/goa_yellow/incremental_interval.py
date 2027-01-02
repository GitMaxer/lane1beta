"""Incremental, independently audited clique interval on one current HKB graph.

A same-process query-local certificate continuation (not state authentication
against arbitrary hostile code). Retains paid greedy witness, partial global
independent color cover and binary branch partition. Every committed snapshot
is independently audited from the *input graph*, reconstructing the entire
branch frontier and checking all retained bounds. No false exact optimum,
no cross-generation reuse, no semantic truth/identity or execution authority.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq,math
try:
    from .hybrid_clique import _Work,_Cutoff,_vertices
    from .fact_compatibility import FactGraph
    from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
except ImportError:
    from anytime_snapshot.hybrid_clique import _Work,_Cutoff,_vertices
    from anytime_snapshot.fact_compatibility import FactGraph
    from anytime_snapshot.hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current

MAX_SPLITS=4096

@dataclass(frozen=True)
class Leaf:
    id:int
    chosen:int
    candidates:int
    upper:int

@dataclass(frozen=True)
class IntervalState:
    phase:str
    greedy:int
    greedy_candidates:int
    best:int
    classes:tuple[int,...]
    singletons:int
    current:int
    uncovered:int
    available:int
    splits:tuple[tuple[int,int],...]
    leaves:tuple[Leaf,...]
    queue:tuple[tuple[int,int,int],...]
    lower:int
    upper:int

@dataclass(frozen=True)
class IntervalStateAudit:
    ok:bool
    work:int
    lower:int|None=None
    upper:int|None=None
    reason:str=''

@dataclass(frozen=True)
class IncrementalIntervalStep:
    state:IntervalState|None
    audit:IntervalStateAudit|None
    work:int
    total_work:int
    solver_work:int
    audit_work:int
    status:str
    new_splits:int
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def ok(self):return self.state is not None and self.audit is not None and self.audit.ok
    @property
    def lower(self):return self.audit.lower if self.ok else None
    @property
    def upper(self):return self.audit.upper if self.ok else None

def _bound(p,r,classes,singletons):
    return r.bit_count()+(p&singletons).bit_count()+sum(bool(p&c) for c in classes)

def _key(leaf):return (-leaf.upper,-leaf.chosen.bit_count(),leaf.id)

def _mask(x,full):return type(x) is int and 0<=x<=full

def audit_interval_state(graph,state,budget):
    """Independent structural verifier, not solver replay or faith in frontier.

    Reconstruct all binary include/exclude leaves from root and split records.
    Every active bound must be represented in queue, every queue item must be
    an actual leaf with exact color-derived upper. Pruned leaves remain in
    partition and are valid only below current independently checked witness.
    """
    m=_Work(budget,graph.size);n=graph.size;full=graph.all_vertices
    def no(reason):return IntervalStateAudit(False,m.used,reason=reason)
    try:
        m.pay(20,8)
        if type(state) is not IntervalState or state.phase not in ('greedy','color','branch'):return no('state_shape')
        if any(not _mask(x,full) for x in (state.greedy,state.greedy_candidates,state.best,state.singletons,
                state.current,state.uncovered,state.available)):return no('mask_shape')
        if (type(state.classes) is not tuple or len(state.classes)>n//2 or type(state.splits) is not tuple
            or len(state.splits)>MAX_SPLITS or type(state.leaves) is not tuple or len(state.leaves)>MAX_SPLITS+1
            or type(state.queue) is not tuple or len(state.queue)>MAX_SPLITS+1):return no('state_bound')
        if type(state.lower) is not int or type(state.upper) is not int:return no('interval_shape')
        # Greedy prefix and next eligible vertices independently reconstructed.
        cand=full
        for v in _vertices(state.greedy):
            m.pay(3,4)
            if (state.greedy^(1<<v))&~graph.rows[v]:return no('greedy_not_clique')
            cand&=graph.rows[v]
        if cand!=state.greedy_candidates:return no('greedy_cursor')
        if state.best!=state.greedy:
            for v in _vertices(state.best):
                m.pay(3,3)
                if (state.best^(1<<v))&~graph.rows[v]:return no('incumbent_not_clique')
        lower=state.best.bit_count()
        if lower<state.greedy.bit_count() or lower!=state.lower:return no('lower_bound')
        # Nontrivial completed colors + current partial class + singleton
        # vertices partition colored set exactly; uncovered remain singleton.
        used=state.singletons
        for c in state.classes:
            m.pay(3,3)
            if not _mask(c,full) or c.bit_count()<2 or c&used:return no('color_shape')
            used|=c
            for v in _vertices(c):
                m.pay(2,3)
                if c&graph.rows[v]:return no('color_conflict')
        available=state.uncovered
        if state.current:
            m.pay(3,3)
            if state.current&used:return no('current_overlap')
            used|=state.current
            for v in _vertices(state.current):
                m.pay(3,5)
                if state.current&graph.rows[v]:return no('current_color_conflict')
                available&=~graph.rows[v]
        else:available=0
        m.pay(8,6)
        if (used&state.uncovered or (used|state.uncovered)!=full or available!=state.available):
            return no('color_partition_or_cursor')
        if state.phase=='greedy':
            if state.classes or state.current or state.singletons or state.uncovered!=full or state.splits or state.leaves or state.queue:
                return no('greedy_phase')
        elif state.greedy_candidates:return no('unfinished_greedy')
        if state.phase!='branch':
            if state.splits or state.leaves or state.queue:return no('nonbranch_state')
            upper=len(state.classes)+state.singletons.bit_count()+state.uncovered.bit_count()+bool(state.current)
        else:
            if state.uncovered or state.current or state.available:return no('unfinished_cover')
            # Every clique extension is represented: at v, all cliques
            # either contain it or do not; include P intersects N(v).
            live={0:(0,full)}
            m.pay(3,1)
            for i,split in enumerate(state.splits):
                m.pay(4,8)
                if (type(split) is not tuple or len(split)!=2 or type(split[0]) is not int
                    or type(split[1]) is not int or not 0<=split[1]<n or split[0] not in live):
                    return no('split_shape')
                parent,v=split;r,p=live.pop(parent);bit=1<<v
                if not p&bit:return no('split_vertex_not_candidate')
                p^=bit;live[2*i+1]=(r|bit,p&graph.rows[v]);live[2*i+2]=(r,p)
            if len(live)!=len(state.leaves):return no('leaf_coverage')
            queued={};prior=[]
            for j,item in enumerate(state.queue):
                m.pay(5,1)
                if type(item) is not tuple or len(item)!=3 or any(type(x) is not int for x in item):return no('queue_shape')
                ident=item[2]
                if ident in queued or ident not in live:return no('queue_duplicate_or_foreign')
                if j and item<state.queue[(j-1)//2]:return no('queue_heap')
                queued[ident]=item
            upper=lower;seen=set()
            for leaf in state.leaves:
                m.pay(5,5)
                if type(leaf) is not Leaf or type(leaf.id) is not int or type(leaf.chosen) is not int or type(leaf.candidates) is not int or type(leaf.upper) is not int or leaf.id in seen or leaf.id not in live or (leaf.chosen,leaf.candidates)!=live[leaf.id]:
                    return no('leaf_partition')
                seen.add(leaf.id)
                # Full root coloring restricted to P remains a valid cover.
                bound=leaf.chosen.bit_count()+(leaf.candidates&state.singletons).bit_count()
                for c in state.classes:
                    m.pay(1,1);bound+=bool(leaf.candidates&c)
                if bound!=leaf.upper:return no('leaf_bound')
                if leaf.id in queued and queued[leaf.id]!=_key(leaf):return no('queue_key')
                if bound>lower and leaf.id not in queued:return no('missing_active_leaf')
                upper=max(upper,bound)
        m.pay(6,2)
        if not 0<=lower<=upper<=n or state.upper!=upper:return no('upper_bound')
        return IntervalStateAudit(True,m.used,lower,upper,'independent_partition_and_cover')
    except _Cutoff:return no('audit_budget')
    except (TypeError,ValueError,AttributeError,KeyError):return no('malformed_state')

def reserve_shape(words,g,b,c,v,cur,s,l,q):
    """Conservative explicit verifier + receipt materialization reservation.

    g,b witness cardinalities; c completed nontriv classes; v completed
    colored vertices; cur current class cardinality; s/l/q tree counts.
    All masks accounted in graph-width words even for Python bigint.
    """
    w=words
    audit=(20+8*w)+(g+b)*(3+4*w)+(c+int(cur>0))*(3+3*w)+v*(2+3*w)+cur*(3+5*w)+(8+6*w)+(6+2*w)
    if l:
        audit+=3+w+s*(4+8*w)+q*(5+w)+l*(5+5*w+c*(1+w))
    material=6+3*w+c+s+l+q
    return audit+material+4 # final owner pin checks

class _Mutable:
    def __init__(self,state,color_vertices):
        self.phase=state.phase;self.greedy=state.greedy;self.gc=state.greedy_candidates;self.best=state.best
        self.classes=list(state.classes);self.singletons=state.singletons;self.current=state.current
        self.uncovered=state.uncovered;self.available=state.available;self.splits=list(state.splits)
        self.leaves={x.id:x for x in state.leaves};self.queue=list(state.queue)
        self.color_vertices=color_vertices
    def shape(self):
        return [self.greedy.bit_count(),(0 if self.best==self.greedy else self.best.bit_count()),len(self.classes),self.color_vertices,
                 self.current.bit_count(),len(self.splits),len(self.leaves),len(self.queue)]
    def snapshot(self):
        lower=self.best.bit_count()
        upper=max((x.upper for x in self.leaves.values()),default=lower) if self.phase=='branch' else (
            len(self.classes)+self.singletons.bit_count()+self.uncovered.bit_count()+bool(self.current))
        upper=max(lower,upper)
        return IntervalState(self.phase,self.greedy,self.gc,self.best,tuple(self.classes),self.singletons,self.current,
               self.uncovered,self.available,tuple(self.splits),tuple(self.leaves.values()),tuple(self.queue),lower,upper)
    def exact(self):
        lower=self.best.bit_count()
        if self.phase=='branch':return not self.queue or -self.queue[0][0]<=lower
        return lower==len(self.classes)+self.singletons.bit_count()+self.uncovered.bit_count()+bool(self.current)

class IncrementalIntervalSearch:
    def __init__(self,binding,world,fg,*,token,total_budget):
        if type(total_budget) is not int or total_budget<0 or token is None:raise ValueError('query token and explicit cap required')
        if type(fg) is not FactGraph or not fg.complete or fg.graph is None or fg.build_receipt is None or not fg.build_receipt.ok or fg.build_receipt.graph is not fg.graph:
            raise ValueError('complete metered current fact graph required')
        self._binding=binding;self._world=world;self._fg=fg;self._graph=fg.graph;self._build=fg.build_receipt;self._token=token
        self._version=fg.version;self._scope=fg.scope;self._scope_version=fg.scope_version
        self._used=0;self._cap=total_budget;self._closed=False;self._last=None;self._audit=None
        g=self._graph;n=g.size
        self._state=IntervalState('greedy',0,g.all_vertices,0,(),0,0,g.all_vertices,0,(),(),(),0,n)
    def _identity(self,world,fg,token):
        if self._closed:return False
        b=self._binding
        if token is not self._token or fg is not self._fg:return False
        if (world is not self._world or not isinstance(b,HKBReadBinding) or b.source_sha256!=PINNED_CORE_SHA256
                or type(world) is not b.map_type or not _binding_current(b) or world.version!=self._version
                or world.scope_versions.get(self._scope)!=self._scope_version
                or fg.graph is not self._graph or fg.build_receipt is not self._build or not self._build.ok or self._build.graph is not self._graph or not fg.complete or fg.version!=self._version or fg.scope!=self._scope or fg.scope_version!=self._scope_version):
            self._closed=True;return False
        return True
    def advance(self,world,fg,*,token,budget):
        if type(budget) is not int or budget<0:raise ValueError('incremental cap')
        cap=min(budget,self._cap-self._used);g=self._graph;m=_Work(cap,g.size);a=None;state=None;split0=len(self._state.splits)
        def finish(status,state0=None,audit0=None,solver=None):
            used=m.used;self._used+=used
            assert self._used<=self._cap
            aw=0 if a is None else a.work
            return IncrementalIntervalStep(state0,audit0,used,self._used,used-aw if solver is None else solver,aw,status,
                 len(state0.splits)-split0 if state0 else 0)
        try:m.pay(4)
        except _Cutoff:return finish('no_work')
        if not self._identity(world,fg,token):return finish('refused_owner')
        # Previous state is frozen and previously independently audited.
        # Thaw only if repeated materialization + new audit solvent.
        old=self._state
        clone=4+len(old.classes)+len(old.splits)+len(old.leaves)+len(old.queue)
        # Shape arithmetic is constant-width-word work, never scan
        # cached colors before checking available budget.
        try:m.pay(3,5)
        except _Cutoff:return finish('retained_previous' if self._last else 'no_audited_interval',self._last,self._audit)
        colored=g.size-old.singletons.bit_count()-old.uncovered.bit_count()-old.current.bit_count()
        shape=[old.greedy.bit_count(),(0 if old.best==old.greedy else old.best.bit_count()),len(old.classes),colored,
               old.current.bit_count(),len(old.splits),len(old.leaves),len(old.queue)]
        if m.used+clone+reserve_shape(m.words,*shape)>m.budget:
            return finish('retained_previous' if self._last else 'no_audited_interval',self._last,self._audit)
        m.pay(clone);s=_Mutable(old,colored)
        def pay(scalar,bitops,shape_after=None):
            sh=s.shape() if shape_after is None else shape_after
            cost=scalar+m.words*bitops
            # Fixed reserve check accounting before mutation.
            if m.used+3+3*m.words+cost+reserve_shape(m.words,*sh)>m.budget:raise _Cutoff
            m.pay(3,3);m.pay(scalar,bitops)
        try:
            while not s.exact():
                sh=s.shape()
                if s.phase=='greedy':
                    if not s.gc:
                        pay(1,1);s.phase='color';continue
                    bit=s.gc&-s.gc;v=bit.bit_length()-1
                    sh[0]+=1
                    if sh[0]>s.best.bit_count():sh[1]=0
                    pay(2,5,sh)
                    s.greedy|=bit;s.gc&=g.rows[v]
                    if s.greedy.bit_count()>s.best.bit_count():s.best=s.greedy
                elif s.phase=='color':
                    if s.current and not s.available:
                        if s.current.bit_count()>=2:
                            sh[2]+=1;sh[3]+=sh[4]
                        sh[4]=0;pay(2,2,sh)
                        if s.current.bit_count()>=2:s.classes.append(s.current);s.color_vertices+=s.current.bit_count()
                        else:s.singletons|=s.current
                        s.current=0;continue
                    if not s.current and not s.uncovered:
                        sh[6]=1;sh[7]=1
                        pay(5+len(s.classes),4+len(s.classes),sh)
                        leaf=Leaf(0,0,g.all_vertices,_bound(g.all_vertices,0,s.classes,s.singletons))
                        s.leaves[0]=leaf;s.queue=[_key(leaf)] if leaf.upper>s.best.bit_count() else []
                        s.phase='branch';continue
                    # Start class atomically with its first member; consume
                    # only candidates in exact unpaid remainder.
                    available=s.available if s.current else s.uncovered
                    bit=available&-available;v=bit.bit_length()-1
                    sh[4]+=1;pay(3,8,sh)
                    s.current|=bit;s.uncovered^=bit;s.available=available&~bit&~g.rows[v]
                else:
                    if not s.queue or len(s.splits)>=MAX_SPLITS:break
                    leaf=s.leaves[s.queue[0][2]]
                    if leaf.upper<=s.best.bit_count():
                        sh[7]-=1;pay(2+2*max(1,math.ceil(math.log2(len(s.queue)+1))),1,sh);heapq.heappop(s.queue);continue
                    # Include/exclude split of an actual active leaf. Both
                    # descendants retained in partition; no hidden pruning.
                    if not leaf.candidates:raise AssertionError('positive gap empty leaf')
                    bit=leaf.candidates&-leaf.candidates;v=bit.bit_length()-1
                    chosen=leaf.chosen|bit;p=leaf.candidates^bit
                    if chosen.bit_count()>s.best.bit_count():sh[1]=chosen.bit_count()
                    sh[5]+=1;sh[6]+=1;sh[7]+=1
                    heapcost=4*max(1,math.ceil(math.log2(len(s.queue)+3)))+6
                    pay(heapcost+8+2*len(s.classes),12+2*len(s.classes),sh)
                    heapq.heappop(s.queue);del s.leaves[leaf.id]
                    idx=len(s.splits);s.splits.append((leaf.id,v))
                    if chosen.bit_count()>s.best.bit_count():s.best=chosen
                    for ident,r,candidates in ((2*idx+1,chosen,p&g.rows[v]),(2*idx+2,leaf.chosen,p)):
                        child=Leaf(ident,r,candidates,_bound(candidates,r,s.classes,s.singletons));s.leaves[ident]=child
                        if child.upper>s.best.bit_count():heapq.heappush(s.queue,_key(child))
        except _Cutoff:pass
        # All mutations maintain solvent independent audit. Snapshot creation
        # charged before materialization; fresh verifier reads root/partition.
        sh=s.shape();material=6+3*m.words+sh[2]+sh[5]+sh[6]+sh[7]
        m.pay(material);state=s.snapshot()
        a=audit_interval_state(g,state,m.budget-m.used-4);m.pay(a.work)
        m.pay(4)
        if not a.ok or not self._identity(world,fg,token):
            self._closed=True;return finish('refused_audit')
        # Commit only freshly independently verified immutable state.
        self._state=state;self._last=state;self._audit=a
        return finish('exact' if a.lower==a.upper else 'audited_interval',state,a)
