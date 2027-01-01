"""Opt-in pure grid-phase reader at the existing C/Prepared numeric boundary.

No change to the default OperatorBank/PreparedResonator/OperatorRuntime or
native clock. Exact event and quarter-turn Cartesian subdomains are explicit;
nonrepresentable continuous inputs can use the existing float reader unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass,fields
from types import MappingProxyType
from hashlib import sha256
import json
import numpy as np
from .engine import KnowledgeFrame,OperatorBank,ZonePage,Program,Phase,Cost,freeze,digest
from .prepared import PreparedResonator,PreparedRead
from .query_session import PreparedModelHandle,StaleSession
from .work_budget import WorkBudget,BudgetExceeded
from .canonical_operator_paths import GridTransform,GridBank,CanonicalPathIndex,PureProgram
from .phasors import SpikeEvents,decode_events,pack_complex


@dataclass(frozen=True)
class DiscreteWork:
    """Extra exact *logical* counters absent from legacy Cost schema.

    Sort items are items submitted to ordering, not comparison/CPU counts.
    Integer modular composition charges both gathers, one add and modulo
    per channel. Event application charges inverse-permutation ordering,
    remap/add/modulo/order, decode and amplitude code terms separately.
    """
    compose_perm_gathers:int=0
    compose_phase_gathers:int=0
    compose_additions:int=0
    compose_modulo:int=0
    canonical_key_bytes_written:int=0
    bank_registration_bytes:int=0
    event_perm_validation_items:int=0
    event_inverse_sort_items:int=0
    event_index_terms:int=0
    event_time_additions:int=0
    event_modulo:int=0
    event_sort_items:int=0
    event_duplicate_check_items:int=0
    event_payload_items:int=0
    event_validate_payload_items:int=0
    decode_phase_terms:int=0
    decode_amplitude_terms:int=0
    cartesian_sign_terms:int=0
    cartesian_validation_reals:int=0
    certificate_compare_reals:int=0
    def __add__(self,other):return DiscreteWork(*(getattr(self,f.name)+getattr(other,f.name)for f in fields(self)))

@dataclass(frozen=True)
class DiscreteBudget:
    caps:dict
    def __post_init__(self):
        c=dict(self.caps)
        # Every novel work class explicitly capped; legacy WorkBudget handles
        # old counters. No unbounded new counter through a partial cap.
        if set(c)!={f.name for f in fields(DiscreteWork)}or any(type(v)!=int or v<0 for v in c.values()):raise ValueError('all exact nonnegative discrete counters required')
        object.__setattr__(self,'caps',MappingProxyType(c))
    @classmethod
    def from_quote(cls,q):return cls({f.name:getattr(q,f.name)for f in fields(DiscreteWork)})
    def require(self,q):
        excess={k:(getattr(q,k),v)for k,v in self.caps.items()if getattr(q,k)>v}
        if excess:raise BudgetExceeded(f'discrete work cap exceeded: {excess}')


def _composition(n,count):return DiscreteWork(compose_perm_gathers=n*count,compose_phase_gathers=n*count,compose_additions=n*count,compose_modulo=n*count,canonical_key_bytes_written=(8*n+8)*count)
def _event_work(n,k,amp,actions):
    return DiscreteWork(event_perm_validation_items=n*actions,event_inverse_sort_items=n*actions,event_index_terms=3*k*actions,event_time_additions=k*actions,event_modulo=k*actions,event_sort_items=k*actions,event_duplicate_check_items=k*actions,event_payload_items=(3 if amp else 2)*k*actions,event_validate_payload_items=(3 if amp else 2)*k*actions,decode_phase_terms=k,decode_amplitude_terms=k if amp else 0)
def _cart_work(n,actions):return DiscreteWork(cartesian_sign_terms=2*n*actions,cartesian_validation_reals=2*n*actions)


def _qturns(op):
    p=4*op.shift_bins.astype(np.int64)
    if np.any(p%op.bins):raise ValueError('not an exact Cartesian quarter-turn grid')
    return p//op.bins


def cartesian_apply(op,x):
    """Exact signed real-coordinate gather for quarter turns, no trig.

    Arbitrary positive amplitudes including off-grid *input* phases remain
    intact. Float signed zeros are preserved through inverse roundtrip.
    """
    if not isinstance(op,GridTransform):raise TypeError('exact grid operator required')
    q=_qturns(op)
    if np.iscomplexobj(x):raise ValueError('real interleaved field required')
    a=np.asarray(x,dtype='<f8')
    if a.shape!=(2*op.width,)or not np.isfinite(a).all():raise ValueError('matching finite interleaved field required')
    v=a.reshape(-1,2)[op.permutation];r=v[:,0];i=v[:,1];out=np.empty_like(v)
    m=q==0;out[m,0]=r[m];out[m,1]=i[m]
    m=q==1;out[m,0]=-i[m];out[m,1]=r[m]
    m=q==2;out[m,0]=-r[m];out[m,1]=-i[m]
    m=q==3;out[m,0]=i[m];out[m,1]=-r[m]
    return freeze(out.ravel())


@dataclass(frozen=True,init=False)
class ExactGridField:
    """Source-local event certificate, verified by exact byte roundtrip.

    No rounding from real h is hidden in this adapter. Caller may explicitly
    project a *new detached frame*, but original C h is not modified and its
    frame identity does not qualify as the projected event signal.
    """
    frame_identity:str
    field:str
    events:SpikeEvents
    value_sha:str
    certificate_work:DiscreteWork
    def __init__(self,frame,field,events,budget):
        if not isinstance(frame,KnowledgeFrame)or field not in frame.names or not isinstance(events,SpikeEvents)or not isinstance(budget,DiscreteBudget):raise ValueError('explicit frame, field, event packet and budget required')
        v=frame.fields()[field];n=len(v)//2
        if len(v)%2 or events.shape!=(n,):raise ValueError('exact event field width required')
        work=DiscreteWork(decode_phase_terms=events.count,decode_amplitude_terms=events.count if events.amplitude_bits else 0,certificate_compare_reals=len(v));budget.require(work)
        reconstructed=pack_complex(decode_events(events)).astype('<f8',copy=False)
        if reconstructed.tobytes()!=v.tobytes():raise ValueError('event representation would change phase/amplitude bytes; continuous fallback or refusal required')
        object.__setattr__(self,'frame_identity',frame.identity);object.__setattr__(self,'field',field);object.__setattr__(self,'events',events)
        object.__setattr__(self,'value_sha',digest(v));object.__setattr__(self,'certificate_work',work)


@dataclass(frozen=True)
class GridPhasePlan:
    page:int
    source:str
    ordered_path:tuple[str,...]
    width:int
    bins:int
    program_cost:int
    cartesian:bool

@dataclass(frozen=True)
class GridQuote:
    mode:str
    numeric:Cost
    discrete:DiscreteWork
    selected:tuple[int,...]
    execution:str
    program_cost_total:int

@dataclass(frozen=True)
class GridPageReceipt:
    page:int
    program:str
    source_field:str
    ordered_path:tuple[str,...]
    program_cost:int
    canonical_sha256:str|None
    source_frame_identity:str
    output_sha256:str
    event_sha256:str|None
    scope:str|None
    numeric_id:int|None
    numeric_cache_hit:bool
    mode:str
    @property
    def execution_permitted(self):return False

@dataclass(frozen=True)
class GridRead:
    frame_identity:str
    values:np.ndarray
    selected:tuple[int,...]
    costs:Cost
    discrete_work:DiscreteWork
    receipts:tuple[GridPageReceipt,...]
    mode:str
    execution:str
    fallback_reason:str|None
    prepared_fallback:PreparedRead|None
    program_cost_total:int
    @property
    def execution_permitted(self):return False


def event_sha(events):
    h=sha256(repr((events.shape,events.bins,events.amplitude_bits,events.max_amplitude)).encode())
    h.update(events.indices.tobytes());h.update(events.time_bins.tobytes())
    if events.amplitude_codes is not None:h.update(events.amplitude_codes.tobytes())
    return h.hexdigest()


class DiscretePhaseReader:
    """Optional prepared-like numeric adapter for serial pure Phase programs.

    Registers the untouched existing PreparedResonator as fallback/reference,
    with genuine PreparedGeneration structure pin. Does not masquerade as an
    original DAG node reader: GridPageReceipt describes actual independent
    page words. Each read is a new pure segment after independent g observation.
    """
    def __init__(self,bank,template,pages,declarations,operator_costs,*,max_depth,max_program_cost,max_read_program_cost,
                 max_distinct=64,max_receipts=128,max_numeric_bytes=32768,source_generation='declared-source'):
        if not isinstance(bank,OperatorBank)or not isinstance(template,KnowledgeFrame):raise TypeError('existing Bank/frame required')
        pages=tuple(pages)
        if not pages or any(not isinstance(p,ZonePage)for p in pages):raise ValueError('existing ZonePages required')
        if any(type(v)!=int or v<1 for v in (max_depth,max_program_cost,max_read_program_cost,max_distinct,max_receipts,max_numeric_bytes))or not isinstance(source_generation,str)or not source_generation or len(source_generation.encode())>64:raise ValueError('explicit bounded immutable source scope required')
        dec=dict(declarations);cost=dict(operator_costs);plans=[];used=set()
        for i,page in enumerate(pages):
            width,_=bank.compile(template,page.program);steps=page.program.steps
            if not steps or any(not isinstance(s,Phase)for s in steps):raise ValueError('only nonempty serial pure Phase programs accepted')
            source=steps[0].src
            if source not in template.names or len(source.encode())>64 or any(a.dst!=b.src for a,b in zip(steps,steps[1:]))or page.program.output!=steps[-1].dst:raise ValueError('no branching, joins, omitted side branches or nonlocal outputs')
            names=tuple(s.operator for s in steps);used.update(names)
            if any(k not in dec or k not in cost or not isinstance(dec[k],GridTransform)or type(cost[k])!=int or not 1<=cost[k]<=2**31-1 or len(k.encode())>64 for k in names):raise ValueError('explicit integer declarations and positive program cost required')
            for k in names:GridTransform.from_declared_phase(bank.phases[k],dec[k])
            if len({(dec[k].width,dec[k].bins)for k in names})!=1:raise ValueError('one grid per serial path')
            if width!=2*dec[names[0]].width or sum(cost[k]for k in names)>max_program_cost or len(names)>max_depth:raise ValueError('path width/cost/depth refused')
            if page.memory.shape[0]!=width:raise ValueError('page memory width mismatch')
            q=True
            try:
                for k in names:_qturns(dec[k])
            except ValueError:q=False
            plans.append(GridPhasePlan(i,source,names,width//2,dec[names[0]].bins,sum(cost[k]for k in names),q))
        self.bank=bank;self.template_signature=(template.names,template.widths);self.pages=pages;self.plans=tuple(plans)
        self.declarations=MappingProxyType({k:dec[k]for k in sorted(used)});self.operator_costs=MappingProxyType({k:cost[k]for k in sorted(used)})
        self.max_depth=max_depth;self.max_program_cost=max_program_cost;self.max_read_program_cost=max_read_program_cost;self.max_distinct=max_distinct;self.max_receipts=max_receipts;self.max_numeric_bytes=max_numeric_bytes;self.source_generation=source_generation
        self.reference=PreparedResonator(bank,template,pages);self.model_handle=PreparedModelHandle(self.reference);self.generation=self.model_handle.generation
        self._segment=0
        self._structure=(self.bank,self.pages,self.plans,self.declarations,self.operator_costs,self.template_signature,self.reference,self.model_handle,self.generation)
        self._limits=(self.max_depth,self.max_program_cost,self.max_read_program_cost,self.max_distinct,self.max_receipts,self.max_numeric_bytes,self.source_generation)
    def _current(self):
        actual=(self.bank,self.pages,self.plans,self.declarations,self.operator_costs,self.template_signature,self.reference,self.model_handle,self.generation)
        if any(a is not b for a,b in zip(actual,self._structure)) or self._limits!=(self.max_depth,self.max_program_cost,self.max_read_program_cost,self.max_distinct,self.max_receipts,self.max_numeric_bytes,self.source_generation) or self.model_handle.generation is not self.generation or not self.generation.structure_current():raise StaleSession('registered prepared/grid model changed; re-register adapter')
    def _bank_fields(self,p,frame,segment):
        ks=tuple(k for k,v in self.declarations.items()if (v.width,v.bins)==(p.width,p.bins))
        ops=tuple(self.declarations[k]for k in ks);cs=tuple(self.operator_costs[k]for k in ks)
        source=self.source_generation+':'+frame.identity+':'+p.source+':'+str(segment);gen=self.generation.content_digest
        prefix=json.dumps([ks,cs,source,gen],separators=(',',':'),ensure_ascii=False).encode()
        # Same payload passed to GridBank signature. Registration includes one
        # serialized identity transform key used by the local index.
        work=DiscreteWork(bank_registration_bytes=4+len(prefix)+sum(len(w.key)for w in ops)+8*p.width+8)
        return (ks,ops,cs,source,gen),work
    def _inputs(self,frame,g):
        self._current()
        if not isinstance(frame,KnowledgeFrame)or (frame.names,frame.widths)!=self.template_signature:raise ValueError('prepared frame signature mismatch')
        g=np.asarray(g,dtype='<f8')
        if g.shape!=(len(self.pages),)or not np.isfinite(g).all()or np.any(g<0)or not np.isclose(g.sum(),1,atol=1e-12):raise ValueError('normalized independent gate required')
        return g,tuple(map(int,np.flatnonzero(g)))
    def _choose(self,frame,selected,mode,certs,allow_fallback):
        if mode not in ('auto','cartesian','event','continuous')or type(allow_fallback)!=bool:raise ValueError('explicit mode/fallback policy')
        if mode=='continuous':return 'continuous',None
        if mode in ('auto','cartesian')and all(self.plans[i].cartesian for i in selected):return 'cartesian',None
        if mode in ('auto','event'):
            good=True
            for i in selected:
                p=self.plans[i];c=certs.get(p.source)
                if not isinstance(c,ExactGridField)or c.frame_identity!=frame.identity or c.field!=p.source or c.events.bins!=p.bins or c.events.shape!=(p.width,):good=False;break
            if good:return 'event',None
            reason='exact_event_certificate_missing_or_wrong_source_or_grid'
        else:reason='operator_not_quarter_turn'
        if allow_fallback:return 'continuous',reason
        raise ValueError(reason)
    def quote(self,frame,g,*,mode='auto',execution='composed',certificates=None,allow_fallback=False):
        if execution not in ('composed','sequential'):raise ValueError('explicit execution backend required')
        g,selected=self._inputs(frame,g);certs={}if certificates is None else dict(certificates);chosen,_=self._choose(frame,selected,mode,certs,allow_fallback)
        declared=sum(self.plans[i].program_cost for i in selected)
        if declared>self.max_read_program_cost:raise BudgetExceeded('aggregate declared pure program budget')
        if chosen=='continuous':return GridQuote(chosen,self.reference.quote(frame,g,trace=True),DiscreteWork(),selected,'sequential',declared)
        cost=Cost();work=DiscreteWork()
        # Bound pessimistic independent compilation/page execution BEFORE
        # considering successful exact-prefix sharing. No cache-hit credit.
        for i in selected:
            p=self.plans[i];page=self.pages[i];n=p.width;L=len(p.ordered_path);actions=1 if execution=='composed'else L
            if execution=='composed':work=work+_composition(n,L)
            if chosen=='cartesian':
                work=work+_cart_work(n,actions);cost=cost+Cost(phase_channels=n*actions,reindex_terms=2*n*actions)
            else:
                e=certs[p.source].events
                work=work+_event_work(n,e.count,e.amplitude_bits,actions);cost=cost+Cost(phase_channels=e.count*actions,reindex_terms=e.count*actions)
            cost=cost+page.preprocessing_cost+Cost(memory_macs=page.memory.size,weight_muls=page.memory.shape[1])
        # Cached numeric state is separately bounded; conservative page cap
        # before any evaluation, even if duplicate transforms would fit.
        if execution=='composed':
            groups={}
            for i in selected:
                p=self.plans[i];groups.setdefault((p.source,p.bins),[]).append(p)
            total_needed=sum(len(group)*(8*group[0].width+8)for group in groups.values())
            if len(selected)>self.max_distinct or len(selected)>self.max_receipts or total_needed>self.max_numeric_bytes:raise BudgetExceeded('aggregate conservative canonical capacity cap')
            for group in groups.values():
                k=len(group);needed=k*(8*group[0].width+8)
                if k>self.max_distinct or k>self.max_receipts or needed>self.max_numeric_bytes:raise BudgetExceeded('explicit per-field conservative canonical capacity cap')
                _,registration=self._bank_fields(group[0],frame,self._segment);work=work+registration
        return GridQuote(chosen,cost,work,selected,execution,declared)
    def read(self,frame,g,budget,discrete_budget,*,mode='auto',execution='composed',certificates=None,allow_fallback=False):
        if not isinstance(budget,WorkBudget)or not isinstance(discrete_budget,DiscreteBudget):raise TypeError('legacy + discrete explicit budgets required')
        g,selected=self._inputs(frame,g);g=np.frombuffer(g.tobytes(),dtype='<f8');certs={}if certificates is None else dict(certificates)
        chosen,reason=self._choose(frame,selected,mode,certs,allow_fallback)
        quote=self.quote(frame,g,mode=mode,execution=execution,certificates=certs,allow_fallback=allow_fallback)
        budget.require(quote.numeric);discrete_budget.require(quote.discrete)
        # Every independent gate observation starts a new pure segment. All
        # canonical maps live in this read-local cache, never across ticks.
        segment=self._segment;self._segment+=1
        if chosen=='continuous':
            r=self.reference.read(frame,g,trace=True,budget=budget)
            return GridRead(frame.identity,r.values,r.selected,r.costs,DiscreteWork(),(),chosen,'sequential',reason,r,quote.program_cost_total)
        initial=frame.identity;states=frame.fields();indices={};compiled={};receipts=[];d=self.pages[0].memory.shape[1];values=np.zeros((len(self.pages),d),dtype='<f8');cost=Cost();work=DiscreteWork()
        if execution=='composed':
            # Admission is a pure pre-pass. Short admitted words may become
            # exact prefixes of later long words; page evaluation/provenance
            # is still in selected page order, never reorders word operators.
            for i in sorted(selected,key=lambda j:(self.plans[j].source,self.plans[j].bins,len(self.plans[j].ordered_path),j)):
                p=self.plans[i];names=p.ordered_path;n=p.width;key=(p.source,p.bins);idx=indices.get(key)
                if idx is None:
                    args,registration=self._bank_fields(p,frame,segment);work=work+registration;bank=GridBank(*args)
                    idx=CanonicalPathIndex(bank,max_depth=self.max_depth,max_cost=self.max_program_cost,max_transforms=self.max_distinct,max_receipts=self.max_receipts,max_numeric_bytes=self.max_numeric_bytes);indices[key]=idx
                before=idx.compilation_steps;r=idx.admit(PureProgram.from_names(names),f'page-{i}');work=work+_composition(n,idx.compilation_steps-before)
                compiled[i]=(r,idx.transform(r))
        for i in selected:
            p=self.plans[i];page=self.pages[i];names=p.ordered_path;n=p.width;r=None
            if execution=='composed':r,op=compiled[i];ops=(op,)
            else:ops=tuple(self.declarations[k]for k in names)
            if chosen=='cartesian':
                x=states[p.source]
                for op in ops:x=cartesian_apply(op,x)
                work=work+_cart_work(n,len(ops));cost=cost+Cost(phase_channels=n*len(ops),reindex_terms=2*n*len(ops));esh=None
            else:
                e=certs[p.source].events
                for op in ops:e=op.apply_events(e)
                x=freeze(pack_complex(decode_events(e)));work=work+_event_work(n,e.count,e.amplitude_bits,len(ops));cost=cost+Cost(phase_channels=e.count*len(ops),reindex_terms=e.count*len(ops));esh=event_sha(e)
            values[i]=(page.feature(x)@page.memory)*g[i];cost=cost+page.preprocessing_cost+Cost(memory_macs=page.memory.size,weight_muls=d)
            receipts.append(GridPageReceipt(i,page.program.name,p.source,names,p.program_cost,op.digest if r is not None else None,initial,digest(x),esh,None if r is None else r.scope,None if r is None else r.numeric_id,False if r is None else r.cache_hit,chosen))
        self._current()
        if initial!=frame.identity or not np.isfinite(values).all():raise RuntimeError('frame/output invalid')
        budget.require(cost);discrete_budget.require(work)
        # Internal receipt conservative quote must dominate all actual terms.
        if any(getattr(cost,f.name)>getattr(quote.numeric,f.name)for f in fields(Cost))or any(getattr(work,f.name)>getattr(quote.discrete,f.name)for f in fields(DiscreteWork)):raise RuntimeError('work quote underestimates execution')
        values=np.frombuffer(values.tobytes(),dtype='<f8').reshape(values.shape)
        return GridRead(initial,values,selected,cost,work,tuple(receipts),chosen,execution,None,None,quote.program_cost_total)


class PinnedDiscreteSession:
    """One detached owner/query/source generation with consecutive logical
    read ordinals. No cache between logical ticks/ZAP observations. Existing
    Runtime cannot substitute this reader without explicit future integration.
    """
    def __init__(self,reader,owner,owner_generation,query,frame,start_tick):
        if not isinstance(reader,DiscretePhaseReader)or owner is None or owner_generation is None or type(start_tick)!=int or start_tick<0 or not isinstance(frame,KnowledgeFrame):raise ValueError('explicit reader, source and owner required')
        q=query.encode()if isinstance(query,str)else query
        if not isinstance(q,bytes)or not q or len(q)>65536:raise ValueError('bounded query')
        reader._current();self.reader=reader;self.owner=owner;self.owner_generation=owner_generation;self.query=q;self.frame_identity=frame.identity;self.generation=reader.generation;self.next_tick=start_tick;self.closed=False;self.boundaries=[]
    def read(self,owner,owner_generation,query,frame,tick,g,budget,discrete_budget,**kwargs):
        q=query.encode()if isinstance(query,str)else query
        if self.closed or owner is not self.owner or owner_generation is not self.owner_generation or q!=self.query or not isinstance(frame,KnowledgeFrame)or frame.identity!=self.frame_identity or tick!=self.next_tick or type(tick)!=int or self.reader.model_handle.generation is not self.generation:
            self.closed=True;raise StaleSession('owner/query/source/model/tick changed')
        try:r=self.reader.read(frame,g,budget,discrete_budget,**kwargs)
        except StaleSession:self.closed=True;raise
        self.next_tick+=1;return r
    def boundary(self,kind):
        if kind not in ('native_tick','zap_observation','reward','authority','opaque'):raise ValueError('known boundary required')
        # Already no retained transform cache; invalidating unknown authority
        # or opaque owner continuity is fail-closed, not a physical action.
        if len(self.boundaries)>=self.reader.max_receipts:self.closed=True;raise StaleSession('boundary ledger exhausted')
        self.boundaries.append(kind)
        if kind in ('authority','opaque'):self.closed=True
    def close(self):self.closed=True
