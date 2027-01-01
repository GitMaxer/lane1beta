"""Deterministic Gram-based planner for the detached budget-page format.

Uses the same candidate set, costs, work proxy and tie order. Only typed
addresses, masks and binding seed enter planning. Cache contains structural
columns/condition decisions, never source values or outputs. Selected pages
still undergo the existing exact SVD and source verification before admission.
"""
from collections import OrderedDict, Counter
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .contract import encode,require
from .joint import factual
from .superposition import Slot,_probe,values,LIMIT,TOL
from .hybrid_pages import HybridPage
from .budget_pages import BudgetMemory,Choice,WIDTHS,MODES,CAP,_bucket,_entry,_wire,_digest,_pareto,_geometry

# Work/byte budget of persistent page data is unchanged; these are independent
# EPHEMERAL planning-cache accounting limits.
COLUMN_BUDGET=8<<20
DECISION_BUDGET=1<<20


class LayoutCache:
    def __init__(self,namespace,seed,*,column_budget=COLUMN_BUDGET,decision_budget=DECISION_BUDGET,digest_keys=True):
        require(type(column_budget) is int and column_budget>=0 and type(decision_budget) is int and decision_budget>=0,'cache byte budgets')
        require(type(digest_keys) is bool,'explicit structural key mode')
        self.namespace=namespace;self.seed=seed;self.column_budget=column_budget;self.decision_budget=decision_budget;self.digest_keys=digest_keys
        self.columns_cache=OrderedDict();self.decisions=OrderedDict();self.column_bytes=0;self.decision_bytes=0
        self.stats=Counter()

    @staticmethod
    def _cost(key,payload):return len(encode(key))+payload

    def columns(self,slot,width):
        key=(width,slot.key,slot.mask)
        if key in self.columns_cache:
            self.stats['column_hits']+=1;entry=self.columns_cache.pop(key);self.columns_cache[key]=entry;return entry[0]
        self.stats['column_misses']+=1
        a=slot.columns(width,self.seed);a.setflags(write=False);cost=self._cost(key,a.nbytes)
        if cost<=self.column_budget:
            while self.column_bytes+cost>self.column_budget:
                self.column_bytes-=self.columns_cache.popitem(last=False)[1][1];self.stats['column_evictions']+=1
            self.columns_cache[key]=(a,cost);self.column_bytes+=cost
            self.stats['peak_column_bytes']=max(self.stats['peak_column_bytes'],self.column_bytes)
        return a

    def condition(self,key,compute):
        # Full canonical structural identity is hashed to a fixed-size cache key.
        # This is not a new factual proof: final page exact decoding still gates
        # admission. Retain the full-key mode as an explicit cache ablation.
        raw=encode(key)
        cache_key=sha256(raw).digest() if self.digest_keys else key
        if cache_key in self.decisions:
            self.stats['decision_hits']+=1;entry=self.decisions.pop(cache_key);self.decisions[cache_key]=entry;return entry[0]
        self.stats['decision_misses']+=1;result=compute();cost=(len(cache_key) if self.digest_keys else len(raw))+8
        if cost<=self.decision_budget:
            while self.decision_bytes+cost>self.decision_budget:
                self.decision_bytes-=self.decisions.popitem(last=False)[1][1];self.stats['decision_evictions']+=1
            self.decisions[cache_key]=(result,cost);self.decision_bytes+=cost
            self.stats['peak_decision_bytes']=max(self.stats['peak_decision_bytes'],self.decision_bytes)
        return result

    def accounting(self):
        return dict(self.stats,column_bytes=self.column_bytes,decision_bytes=self.decision_bytes,
                    column_budget=self.column_budget,decision_budget=self.decision_budget,digest_keys=self.digest_keys,
                    column_entries=len(self.columns_cache),decision_entries=len(self.decisions))


def _matrix_bytes(*arrays):return sum(a.nbytes for a in arrays if a is not None)


class _GramPrefix:
    """Append-only per-start/width prefix, with rank-k Gram downdate for anchors."""
    def __init__(self,cache,width):
        self.cache=cache;self.width=width;self.n=0;self.count=0
        self.full=np.empty((width,0));self.rel=np.empty((width,0));self.gb=np.empty((0,0));self.gh=np.empty((0,0))

    @staticmethod
    def _append_gram(g,old,new):
        cross=old.T@new
        return np.block([[g,cross],[cross.T,new.T@new]])

    def ensure(self,slots):
        while self.count<len(slots):
            slot=slots[self.count];c=self.cache.columns(slot,self.width)
            n_new=self.n+slot.mask.bit_count()
            rel=c[:,np.arange(c.shape[1])%4!=3]
            # Bound channel: old stable Gram plus new columns.
            gb=self._append_gram(self.gb,self.full,c)
            # Hybrid channel: as direct ordinal anchors consume more rows,
            # subtract those rows' outer products from old relational Gram.
            delta=self.rel[self.n:n_new,:]
            gh=self._append_gram(self.gh-delta.T@delta,self.rel[n_new:,:],rel[n_new:,:])
            f=np.column_stack((self.full,c));r=np.column_stack((self.rel,rel))
            peak=_matrix_bytes(self.full,self.rel,self.gb,self.gh,c,rel,delta,gb,gh,f,r)
            self.cache.stats['peak_prefix_arrays_modelled']=max(self.cache.stats['peak_prefix_arrays_modelled'],peak)
            self.full,self.rel,self.gb,self.gh=f,r,gb,gh;self.n=n_new;self.count+=1
            self.cache.stats['gram_extensions']+=1

    def test(self,slots,mode):
        self.ensure(slots)
        if mode=='hybrid':g=self.gh*(self.width/(self.width-self.n));identity=True
        else:g=self.gb;identity=False
        # All decisions use conservative numerical margins; exact borderline
        # SVD fallback. A final accepted page still uses stock exact unbind.
        diag=np.diag(g);row=np.sum(np.abs(g),axis=1)-np.abs(diag)
        magnitude=max(1.,float(np.max(np.abs(diag)+row)))
        eps=1e-8*magnitude
        lo=float(np.min(diag-row));hi=float(np.max(diag+row))
        if identity:lo=min(1.,lo);hi=max(1.,hi)
        if lo>eps and (hi+eps)/(lo-eps)<LIMIT**2:
            self.cache.stats['gershgorin_accept']+=1;return float(np.sqrt((hi+eps)/(lo-eps)))
        # Principal 2x2 submatrix gives a lower bound on full condition.
        # Normalization leaves diagonals ~1; avoid relying on exact unity.
        corr=np.abs(g)/np.sqrt(np.outer(diag,diag));np.fill_diagonal(corr,0.)
        pair=float(np.max(corr)) if len(corr) else 0.
        # For unequal diagonals, condition at least that of unit diagonals
        # at the same correlation. Margin protects against FP near threshold.
        if pair-eps>(LIMIT**2-1)/(LIMIT**2+1):
            self.cache.stats['pair_reject']+=1;return None
        # Cholesky certificate: Gershgorin provides an upper eigenvalue bound U.
        # If G - shift I has a factor L with <= eps backward residual then
        # G >= (shift-eps)I in spectral order. Choose shift above U/LIMIT².
        # This certifies the condition threshold without computing every eigenvalue.
        shift=(hi+eps)/(LIMIT**2)+4*eps
        shifted=g.copy();shifted.flat[::len(g)+1]-=shift
        self.cache.stats['chol_attempts']+=1
        try:
            l=np.linalg.cholesky(shifted)
            residual=l@l.T-shifted
            bound=float(np.max(np.sum(np.abs(residual),axis=1)))
            self.cache.stats['peak_chol_arrays_modelled']=max(self.cache.stats['peak_chol_arrays_modelled'],_matrix_bytes(g,corr,shifted,l,residual))
            if np.isfinite(bound) and bound<=eps and shift-eps>0:
                self.cache.stats['chol_accept']+=1
                return float(np.sqrt((hi+eps)/(shift-eps)))
        except np.linalg.LinAlgError:
            pass
        self.cache.stats['eigen_solves']+=1
        self.cache.stats['peak_eigen_arrays_modelled']=max(self.cache.stats['peak_eigen_arrays_modelled'],_matrix_bytes(g,corr,diag,row))
        ev=np.linalg.eigvalsh(g);lo=float(ev[0]);hi=float(ev[-1])
        if identity:lo=min(1.,lo);hi=max(1.,hi)
        if lo>eps and (hi+eps)/(lo-eps)<LIMIT**2:
            self.cache.stats['eigen_accept']+=1;return float(np.sqrt(hi/lo))
        if hi-eps>LIMIT**2*max(0.,lo+eps):
            self.cache.stats['eigen_reject']+=1;return None
        self.cache.stats['svd_boundary_fallback']+=1
        return _geometry(tuple((s.key,s.mask) for s in slots),self.cache.seed,self.width,mode)


def _slot_cost(slot):return len(encode((slot.key,hex(slot.mask),slot.proof)))+1


def _lb(facets,slot_bytes):
    """Exact lower bound: payload must accommodate four raw coefficients/facet.

    Any nonempty suffix also pays at least one fixed-size page envelope. This
    cannot exclude a feasible stock candidate; width-512 costs 2 width-256 units.
    """
    if not facets:return 0
    return ((4*facets+255)//256)*2048+slot_bytes+len(encode([256,0,[]]))


def _unroll(node):
    result=[]
    while node is not None:node,c=node;result.append(c)
    return tuple(reversed(result))


def _frontier(slots,max_cost,cache):
    slots=tuple(sorted(slots,key=lambda s:s.key));n=len(slots)
    facet=np.array([0,*np.cumsum([s.mask.bit_count() for s in slots])],dtype=np.int64)
    metadata=np.array([0,*np.cumsum([_slot_cost(s) for s in slots])],dtype=np.int64)
    dp=[{} for _ in range(n+1)];dp[0][0]=(0,None)
    for i in range(n):
        if not dp[i]:continue
        states=_pareto(dp[i]);dp[i].clear()
        min_prefix=min(states)
        accum={width:_GramPrefix(cache,width) for width in WIDTHS}
        contexts=set()
        for j in range(i+1,n+1):
            count=int(facet[j]-facet[i]);contexts.add(slots[j-1].key[1])
            if 4*count>512:break
            suffix=_lb(int(facet[-1]-facet[j]),int(metadata[-1]-metadata[j]))
            for width in WIDTHS:
                if 4*count>width or (j-i>1 and 4*count>width*CAP):continue
                cost=width*8+len(encode([width,0,[]]))+int(metadata[j]-metadata[i])
                if min_prefix+cost+suffix>max_cost:
                    cache.stats['byte_prunes']+=1;continue
                segment=slots[i:j];signature=tuple((s.key,s.mask) for s in segment)
                for mode in MODES:
                    condition=cache.condition((width,mode,signature),lambda:accum[width].test(segment,mode))
                    cache.stats['peak_prefix_live_bytes']=max(cache.stats['peak_prefix_live_bytes'],sum(_matrix_bytes(g.full,g.rel,g.gb,g.gh) for g in accum.values()))
                    if condition is None:continue
                    q=3*count if mode=='hybrid' else 4*count;rows=width-count if mode=='hybrid' else width
                    work=(rows*q*q+q*q*q)*(2*(j-i)+len(contexts))
                    choice=Choice(segment,width,mode,condition,cost,work)
                    for prev,(effort,node) in states.items():
                        new=prev+cost;total=effort+work
                        if new+suffix<=max_cost and (new not in dp[j] or total<dp[j][new][0]):
                            dp[j][new]=(total,(node,choice))
        cache.stats['max_prefix_frontier_states']=max(cache.stats['max_prefix_frontier_states'],len(states))
        cache.stats['max_pending_states']=max(cache.stats['max_pending_states'],sum(map(len,dp)))
    return {cost:(work,_unroll(path)) for cost,(work,path) in _pareto(dp[n]).items()}


def allocate_fast(groups,seed,max_cost,optimize='latency',cache=None):
    if cache is None:cache=LayoutCache('layout-only',seed)
    require(cache.seed==seed,'foreign seed cache')
    lower={k:_lb(sum(s.mask.bit_count() for s in slots),sum(_slot_cost(s) for s in slots)) for k,slots in groups.items()}
    total_lower=sum(lower.values());require(total_lower<=max_cost,'budget: no conditioned allocation')
    states={0:(0,())};rest=total_lower
    for k in sorted(groups):
        rest-=lower[k]
        frontier=_frontier(groups[k],max_cost-total_lower+lower[k],cache)
        nxt={}
        for c1,(w1,p1) in states.items():
            for c2,(w2,p2) in frontier.items():
                cost=c1+c2;work=w1+w2
                if cost+rest<=max_cost and (cost not in nxt or work<nxt[cost][0]):nxt[cost]=(work,p1+p2)
        states=_pareto(nxt)
        if not states:break
    require(bool(states),'budget: no conditioned allocation')
    return min(states.items(),key=lambda kv:(kv[0],kv[1][0]) if optimize=='memory' else (kv[1][0],kv[0]))[1][1]


@dataclass(frozen=True)
class FastBudgetMemory(BudgetMemory):
    _layout_cache: object=field(default=None,init=False,repr=False,compare=False)

    def refresh(self):
        require((self.epoch==-1 and not self.blocks and self.generation=='') or (self.epoch>=0 and self.content_current()),'corrupt prior budget generation')
        trusted=self._validated_generation==self.generation
        cache=self._layout_cache
        if not trusted or cache is None or cache.namespace!=self.owner._owner.namespace or cache.seed!=self.seed:
            cache=LayoutCache(self.owner._owner.namespace,self.seed)
        if trusted and self.current():return self
        body=self.owner;epoch=body._atlas.epoch
        items={};groups={};source_scan=0
        for prefix in sorted(body._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:continue
            left,right=body.roles[pred];key=prefix+(right if role==left else left,)
            source_scan+=1;f=factual(body,_probe(key))
            if f.paired.rows:
                slot=Slot.from_facts(key,f);items[key]=f.paired;groups.setdefault(_bucket(slot),[]).append(slot)
        old={}
        if trusted:
            for p in self.blocks:old.setdefault(_bucket(p.slots[0]),[]).append(p)
        kept=[];changed={};fixed=[]
        for k,slots in groups.items():
            prior=old.get(k,[])
            old_slots=sorted((s for p in prior for s in p.slots),key=lambda s:s.key)
            now=sorted(slots,key=lambda s:s.key)
            if old_slots==now:kept.extend(prior)
            elif [(s.key,s.mask) for s in old_slots]==[(s.key,s.mask) for s in now]:
                # Revision-only: no geometric change. Preserve prior layout and
                # recompute only the page with changed source pins.
                lookup={s.key:s for s in now}
                for page in prior:
                    current=tuple(lookup[s.key] for s in page.slots)
                    if current==page.slots:kept.append(page);continue
                    width=len(page.vector);mode=page.mode
                    cost=8*width+len(encode(_entry(current,width,mode)))+1
                    fixed.append(Choice(current,width,mode,0.,cost,0))
            else:changed[k]=slots
        # Hard budget charges the exact detailed metadata, generation and epoch.
        # A conservative extra byte accounts for page-array delimiters.
        remaining=self.budget-len(_wire(self,()))-72
        remaining-=sum(8*len(p.vector)+len(encode(_entry(p.slots,len(p.vector),p.mode)))+1 for p in kept)
        require(remaining>=0,'budget: fixed untouched pages exceed budget')
        remaining-=sum(c.cost for c in fixed)
        require(remaining>=0,'budget: source revision exceeds fixed layout')
        plan=tuple(fixed)+allocate_fast(changed,self.seed,remaining,self.optimize,cache)
        pages=list(kept); prior_exact={ (p.slots,len(p.vector),p.mode): p for p in self.blocks} if trusted else {}
        reused=len(kept)
        for c in plan:
            same=prior_exact.get((c.slots,c.width,c.mode))
            if same is not None:pages.append(same);reused+=1;continue
            blank=HybridPage(c.slots,bytes(8*c.width),c.mode)
            x=np.concatenate([values(items[s.key]) for s in c.slots]);v=blank.design(self.seed)@x
            actual=HybridPage(c.slots,v.astype('<f8').tobytes(),c.mode)
            decoded=actual.unbind(self.seed)
            require(decoded is not None and all(np.max(abs(values(decoded[s.key])-values(items[s.key])))<TOL for s in c.slots),'candidate exact source recovery failed')
            pages.append(actual)
        pages=tuple(sorted(pages,key=lambda p:min(s.key for s in p.slots)))
        result=FastBudgetMemory(body,self.predicates,self.seed,self.budget,epoch,pages,_digest(self,pages),self.optimize)
        require(body._atlas.epoch==epoch and result.content_current(),'stale or budget exceeded')
        object.__setattr__(result,'_validated_generation',result.generation)
        object.__setattr__(result,'_planned_pages',len(plan));object.__setattr__(result,'_reused_pages',reused);object.__setattr__(result,'_source_scan',source_scan);object.__setattr__(result,'_layout_cache',cache)
        return result


    def planning_accounting(self):
        return {} if self._layout_cache is None else self._layout_cache.accounting()
