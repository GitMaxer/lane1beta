"""Fixed detached sole transport M under unchanged original source CAS.
Independent complete source proof and exact original Page reconstruction;
no shared TYPES patch or persistent ordinary Memory/Page copy.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from time import perf_counter_ns
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.issuance import Gate,Pending
from ..purple_hkb_delta_issuance_jan01.directory import apply,seal,records,descriptor,lookup
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap as atlas_bootstrap
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,initial_descriptors
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_same_owner_tape_jan01.observer import derive
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_concrete_shared_body_jan01.body import op_proofs
from ..purple_shared_basis_jan01.codec import Policy,GeometryCache,refs,pack_slots,pages_for,LATTICE
from ..purple_shared_basis_jan01.gate import source,match,bootstrap,verify as verify_original
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_integer_residual_jan01.fast_capture import bootstrap as fast_bootstrap,pack as original_geo_pack,pages_for as original_geo_pages
from ..purple_persistent_shared_jan01.gate import combined_cost
from ..purple_vector_capture_jan01.capture import pack as vector_pack,pages_for as vector_pages
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_native_adic_source_jan01.memory import TransportPage,TransportMemory
from ..purple_cached_adic_transport_jan01 import basis
from ..purple_native_adic_compile_jan01 import compiler
from ..purple_native_adic_plan_jan01 import kernel as decoder
from ..purple_native_adic_source_jan01 import encoder
from . import planner
from ..purple_geometric_bitplanes_jan01.transport import Envelope

def inventory(m,root,count,pins=None):
    require(type(m)is TransportMemory and m.content_current()and len(m._index)==count,'malformed incomplete sole transport M');inv=records(root);expected={s.key:descriptor(s)for p in m.pages for s in p.slots};require(inv==expected and len(expected)==sum(len(p.slots)for p in m.pages),'source omitted/replaced slot')
    if pins is not None:require(set(pins)=={id(p)for p in m.pages}and all(pins[id(p)][0]is p and pins[id(p)][1]==p.auth_pin for p in m.pages),'incomplete authenticated transport pins')
    return inv

def verify(m,root,count,cache,stats,prior=None,pins=None,source_mode="python"):
    require(m.current(),'candidate source epoch changed');inv=inventory(m,root,count)
    oldpins={}if pins is None else pins;oldtemplates={}if prior is None else dict(prior.memory.templates);newtemplates=dict(m.templates)
    if prior is not None:
        require(prior.memory.content_current()and prior.pages is prior.memory.pages and prior.generation==prior.memory.generation and prior.transport_root==prior.memory.transport_root,'altered prior transport M');inventory(prior.memory,prior.root,prior.count,oldpins)
    new={};checked=reused=0
    for p in m.pages:
        ids,_,_=p.metadata(m.policy);needed=set(ids)-{0}
        if id(p)in oldpins and oldpins[id(p)][0]is p and oldpins[id(p)][1]==p.auth_pin and all(oldtemplates.get(i)==newtemplates.get(i)for i in needed):reused+=1
        else:
            fields=p.decode(m.policy,m.templates,cache,stats,source_mode);require(type(fields)is dict and set(fields)=={s.key for s in p.slots},'unrecoverable exact transport page')
            for s in p.slots:
                require(fields[s.key].mask==s.mask and descriptor(s)==inv[s.key],'transport slot mask/source descriptor');f=source(m.owner,s.key,s);require(match(fields[s.key],f,m.policy),'changed source content');checked+=1
        new[id(p)]=(p,p.auth_pin)
    return new,dict(verification_fact_reads=checked,reused_pages=reused,changed_pages=len(m.pages)-reused)

@dataclass(frozen=True)
class TransportIssued:
    gate:object
    memory:TransportMemory
    epoch:int
    root:object
    count:int
    generation:str
    transport_root:str
    pages:tuple
    source_seal:str
    metrics:object
    def current(self):
        g=self.gate;m=self.memory
        try:return type(g)is TransportGate and g.method==g._method and g.read_mode==g._read_mode and g.restore_mode==g._restore_mode and g.mixed==g._mixed and g.meta is g._meta and g.meta.cap==planner.RESERVE and g.combined_budget==g._cap and g.basis is g._basis_ref and (g.basis is None and g._basis_cap==0 or g.basis is not None and g.basis.budget==g._basis_cap)and g.issued is self and g.pending is None and g.guard.current()and self.epoch==g.guard.epoch==m.epoch and m.owner is g.owner and m.policy==g.policy and m.pages is self.pages and m.generation==self.generation and m.transport_root==self.transport_root and self.source_seal==seal(self.root)and g._source_root is self.root and len(m._index)==self.count and m.content_current()and set(g._page_pins)=={id(p)for p in self.pages}and all(g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==p.auth_pin for p in self.pages)
        except (ValueError,TypeError,AttributeError):return False
    def read_batch(self,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded direct transport query')
        if not self.current():return tuple(('stale_or_pending',None)for _ in keys)
        m=self.memory;g=self.gate
        try:inv=inventory(m,self.root,self.count,g._page_pins)
        except (ValueError,TypeError,AttributeError):return tuple(('interference',None)for _ in keys)
        groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];require(g._page_pins[id(p)][0]is p and g._page_pins[id(p)][1]==p.auth_pin,'current authenticated spectrum pin');f=p.decode_read(m.policy,m.templates,g.cache,g.stats,g.read_mode,g.basis,g.restore_mode)
            if type(f)is not dict or set(f)!={s.key for s in p.slots}or any(f[s.key].mask!=s.mask or descriptor(s)!=inv.get(s.key)for s in p.slots):
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    fact=factual(m.owner,_probe(k));ok=fact.evidence.status=='observed'and fact.paired.rows and Slot.from_facts(k,fact)==slots[k]and descriptor(slots[k])==lookup(self.root,k)and match(f[k],fact.paired,m.policy);checked[k]=('recovered',f[k])if ok else('interference',None);g.stats['source_proofs']+=1
                out[i]=checked[k]
        return tuple(out)if self.current()else tuple(('stale_or_pending',None)for _ in keys)

class TransportGate(Gate):
    # Existing protected source CAS and complete event transition exactly.
    commit=PersistentCompactGate.commit
    def __init__(self,owner,policy,combined_budget,method,cache_budget=240<<10,pair_budget=0,work=32<<20,share_metadata=True,read_mode='cached',basis_budget=192<<10,basis_streak=2,basis_storage='zlib',restore_mode='native',mixed=True):
        require(type(owner)is KnowledgeBody and type(policy)is Policy and policy.lattice_bits==40 and method in('raw','generic','geo','adic')and read_mode in('strict','dense','bitset','cached')and (method not in('geo','adic')or policy.carrier=='geo')and all(p in owner.roles for p in policy.predicates)and type(combined_budget)is int and 0<combined_budget<=2**31,'fixed sole transport owner/codec')
        PersistentAtlas.attach(owner,share_metadata=share_metadata);epoch=owner._atlas.epoch;require(atlas_bootstrap(owner).seal==owner._atlas._state.seal,'incomplete immutable Atlas bootstrap');self.owner=owner;self.policy=policy;require(type(mixed)is bool and method=='adic'and read_mode=='cached'and basis_budget==192<<10 and basis_storage=='zlib','fixed mixed planner research policy');self.mixed=self._mixed=mixed;self.meta=planner.Meta();self._meta=self.meta;self.predicates=policy.predicates;self.combined_budget=combined_budget;self._cap=combined_budget;self.method=method;self._method=method;self.read_mode=read_mode;self._read_mode=read_mode;require(restore_mode in('python','native'),'fixed original reconstruction candidate');self.restore_mode=self._restore_mode=restore_mode;self.cache=IntegerCache(cache_budget,pair_budget,work)if policy.carrier=='geo'else GeometryCache(0,work);self.stats=Counter();require((read_mode=='cached' and method=='adic' and 32<<10<=basis_budget<=256<<10 and cache_budget+basis_budget+planner.RESERVE==448<<10)or(read_mode!='cached'and basis_budget==0),'fixed modular cache policy');self.basis=basis.Cache(basis_budget,work,basis_streak,basis_storage)if basis_budget else None;self._basis_cap=basis_budget;self._basis_ref=self.basis
        inc=Incidence(owner);expected,n=initial_descriptors(owner,policy);root,_=apply(None,expected);fn=fast_bootstrap if policy.carrier=='geo'else bootstrap;ordinary,s=fn(owner,policy,root,self.cache);verify_original(ordinary,root,len(expected),self.cache)
        pages=tuple(self.wrap(p,ordinary.templates)for p in ordinary.pages);m=TransportMemory.assemble(owner,policy,epoch,ordinary.templates,pages);require(m.generation==ordinary.generation,'exact bootstrap generation');del ordinary
        pm={}
        if self.mixed:m,pm=planner.plan(m,root,inc,combined_budget,self.meta,self.stats,self.cache.work)
        pins,v=verify(m,root,len(expected),self.cache,self.stats,source_mode=self.restore_mode);require(combined_cost(m,inc,root)['combined']<=combined_budget and epoch==owner._atlas.epoch,'bootstrap transport cap');self.incidence=inc;self.guard=PersistentGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins;self.transition=None;self.issued=TransportIssued(self,m,epoch,root,len(expected),m.generation,m.transport_root,m.pages,seal(root),MappingProxyType(dict(s|v|pm,bootstrap_fact_reads=n,**inc.metrics)));require(self.issued.current(),'bootstrap changed')
        self.closure_state=owner._atlas._state;self.closure_journal_len=len(owner._journal);self._pending_operations=()
    @classmethod
    def restore_wire(cls,owner,raw,combined_budget,method,cache_budget=240<<10,pair_budget=0,work=32<<20,share_metadata=True,read_mode='cached',basis_budget=192<<10,basis_streak=2,basis_storage='zlib',restore_mode='native',mixed=True):
        require(type(owner)is KnowledgeBody and method in('raw','generic','geo','adic')and read_mode in('strict','dense','bitset','cached')and type(combined_budget)is int and 0<combined_budget<=2**31,'fixed transport restore owner/codec')
        PersistentAtlas.attach(owner,share_metadata=share_metadata);restore_stats=Counter();m=TransportMemory.from_wire(owner,raw,restore_mode,restore_stats,work);policy=m.policy;require(m.current()and (method not in('geo','adic')or policy.carrier=='geo')and all(p.kind=='original'if method=='raw'else p.kind in('original','generic')if method=='generic'else p.kind in('original','generic','outer3') if method=='geo' else p.kind in('original','generic','outer3','adic8')for p in m.pages)and all(p in owner.roles for p in policy.predicates)and atlas_bootstrap(owner).seal==owner._atlas._state.seal,'transport restore source/codec binding')
        self=cls.__new__(cls);self.owner=owner;self.policy=policy;require(type(mixed)is bool and method=='adic'and read_mode=='cached'and basis_budget==192<<10 and basis_storage=='zlib','fixed mixed planner research policy');self.mixed=self._mixed=mixed;self.meta=planner.Meta();self._meta=self.meta;self.predicates=policy.predicates;self.combined_budget=combined_budget;self._cap=combined_budget;self.method=method;self._method=method;self.read_mode=read_mode;self._read_mode=read_mode;require(restore_mode in('python','native'),'fixed original reconstruction candidate');self.restore_mode=self._restore_mode=restore_mode;self.cache=IntegerCache(cache_budget,pair_budget,work)if policy.carrier=='geo'else GeometryCache(0,work);self.stats=restore_stats;require((read_mode=='cached' and method=='adic' and 32<<10<=basis_budget<=256<<10 and cache_budget+basis_budget+planner.RESERVE==448<<10)or(read_mode!='cached'and basis_budget==0),'fixed modular cache policy');self.basis=basis.Cache(basis_budget,work,basis_streak,basis_storage)if basis_budget else None;self._basis_cap=basis_budget;self._basis_ref=self.basis;inc=Incidence(owner);expected,n=initial_descriptors(owner,policy);root,_=apply(None,expected);pins,v=verify(m,root,len(expected),self.cache,self.stats,source_mode=self.restore_mode);require(combined_cost(m,inc,root)['combined']<=combined_budget,'restore hard cap')
        self.incidence=inc;self.guard=PersistentGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins;self.transition=None;self.issued=TransportIssued(self,m,m.epoch,root,len(expected),m.generation,m.transport_root,m.pages,seal(root),MappingProxyType(dict(v,restore_fact_reads=n,**inc.metrics)));require(self.issued.current(),'restored source changed');self.closure_state=owner._atlas._state;self.closure_journal_len=len(owner._journal);self._pending_operations=();return self
    def wrap(self,p,d):
        # Bound transient numeric word/bitplane matrices and candidate buffers.
        work=65536+max(1,p.width,2*sum(s.mask.bit_count()for s in p.slots))*1024+4*len(p.payload);
        if self.method=='adic'and p.mode==LATTICE:
            l=Envelope.from_page(p,self.policy,d).layout(self.policy);work+=max(encoder.work_bound(l),compiler.work_bound(l,8)+decoder.WORK if self.restore_mode=='native' else basis.work_bound(l,8))
        require(work<=self.cache.work,'transport encoder workspace');self.stats['transport_work_peak']=max(self.stats['transport_work_peak'],work);t=perf_counter_ns();z=TransportPage.make(p,self.policy,d,self.method,self.stats,self.restore_mode,self.cache.work);self.stats['wrap_ns']+=perf_counter_ns()-t;return z
    def prune(self,pages,d):
        use,anchors=refs(pages,self.policy);remove={i for i,_ in d if anchors[i]==0}
        if not remove:return pages,d,0
        keep=tuple((i,p)for i,p in d if i not in remove);out=[];recode=0
        for p in pages:
            ids,_,_=p.metadata(self.policy)
            if set(ids)&remove:
                f=p.decode(self.policy,d,self.cache,self.stats,self.restore_mode);require(f is not None,'old residual decode failed');out.extend(self.wrap(q,keep)for q in pack_slots(p.slots,f,self.policy,keep,self.cache));recode+=1
            else:out.append(p)
        use,anchors=refs(out,self.policy);require(all(anchors[i]>0 for i,_ in keep),'anchor cascade');return tuple(out),keep,recode
    def build_candidate(self,d):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'stale pending transport')
        m=self.issued.memory;expected=records(d.root);slots={k:Slot(k,int(v[0],16),v[1])for k,v in expected.items()};known=set();kept=[];build=[];fetch=0;decoded_fields={};changed=0
        for p in m.pages:
            survivors=tuple(slots[s.key]for s in p.slots if s.key in slots);known.update(s.key for s in survivors)
            if survivors==p.slots:kept.append(p);continue
            changed+=1
            if not survivors:continue
            oldf=p.decode(m.policy,m.templates,self.cache,self.stats,self.restore_mode);require(oldf is not None,'unrecoverable prior transport numeric page')
            for s in survivors:
                if s in p.slots:decoded_fields[s.key]=oldf[s.key]
                else:require(s.key in d.affected,'source declared delta mismatch');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
            try:raw=vector_pack(survivors,decoded_fields,m.policy,m.templates,self.cache,self.stats,'vector')
            except (ValueError,TypeError,AttributeError):self.stats['capture_fallback']+=1;raw=(original_geo_pack if m.policy.carrier=='geo'else pack_slots)(survivors,decoded_fields,m.policy,m.templates,self.cache)
            build.extend(self.wrap(q,m.templates)for q in raw);del raw
        new=tuple(s for k,s in sorted(slots.items())if k not in known)
        for s in new:require(s.key in d.affected,'new source omitted delta');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
        try:raw=vector_pages(new,decoded_fields,m.policy,m.templates,self.cache,self.stats,'vector')
        except (ValueError,TypeError,AttributeError):self.stats['capture_fallback']+=1;raw=(original_geo_pages if m.policy.carrier=='geo'else pages_for)(new,decoded_fields,m.policy,m.templates,self.cache)
        build.extend(self.wrap(q,m.templates)for q in raw);del raw
        pages,t,rebase=self.prune(tuple(kept)+tuple(build),m.templates);z=TransportMemory.assemble(m.owner,m.policy,m.owner._atlas.epoch,t,pages);q={}
        if self.mixed:z,q=planner.plan(z,d.root,self.incidence,self.combined_budget,self.meta,self.stats,self.cache.work)
        return z,dict(source_fetch=fetch,changed_pages=changed,rebased=rebase,retired_templates=len(m.templates)-len(t),initial_reuse=len(kept))|q
    def issue(self,candidate,d,*,budget=None):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'forged transport delta');m,stats=candidate;require(type(m)is TransportMemory and m.owner is self.owner and m.policy==self.policy and m.epoch==d.epoch and self.method==self._method and self.read_mode==self._read_mode and self.restore_mode==self._restore_mode and self.mixed==self._mixed and self.meta is self._meta and self.meta.cap==planner.RESERVE and self.combined_budget==self._cap and all(p.kind=='original'if self.method=='raw'else p.kind in('original','generic')if self.method=='generic'else p.kind in('original','generic','outer3') if self.method=='geo' else p.kind in('original','generic','outer3','adic8')for p in m.pages),'foreign transport codec');require(self.issued.root is self._source_root and self.issued.source_seal==seal(self.issued.root),'altered old root')
        cap=self.combined_budget if budget is None else budget;require(type(cap)is int and cap==self.combined_budget,'immutable combined cap');pins,v=verify(m,d.root,d.count,self.cache,self.stats,self.issued,self._page_pins,self.restore_mode);require(combined_cost(m,self.incidence,d.root)['combined']<=cap,'combined hard transport cap');require(self.guard.current()and m.current()and m.content_current(),'source changed during transport issue')
        x=TransportIssued(self,m,d.epoch,d.root,d.count,m.generation,m.transport_root,m.pages,seal(d.root),MappingProxyType(dict(d.metrics)|stats|v));self.issued=x;self._page_pins=pins;self._source_root=d.root;self.pending=None;require(x.current(),'transport issue changed');return x
    def consume(self):
        d=self.transition;require(type(d)is Transition and d.current()and id(self.closure_state)==d.prior_state_id and self.closure_journal_len==d.prior_journal_len,'missed transition');self.state=self.closure_state
        try:events,transient,direct,prefixes=derive(self,d);require(d.current()and id(self.state)==d.prior_state_id,'changed transition')
        finally:del self.state
        self.closure_state=d.current_state;self.closure_journal_len=d.current_journal_len;self.stats['closure_events']+=len(events);self.stats['closures']+=1
    def write(self,ops):
        require(self.issued.current(),'source pending or invalid');proofs=op_proofs(self.owner,ops);t=perf_counter_ns();d=self.commit(self.prepare(self.issued,ops));self.stats['commit_ns']+=perf_counter_ns()-t;self.stats['commit_calls']+=1;self._pending_operations=proofs;self.consume();return self.resume()
    def resume(self):
        d=self.pending;require(type(d)is Pending,'no current pending transport');t=perf_counter_ns()
        try:c=self.build_candidate(d);self.stats['candidate_ns']+=perf_counter_ns()-t;t=perf_counter_ns();x=self.issue(c,d);self.stats['issue_ns']+=perf_counter_ns()-t;self.stats['issue_calls']+=1
        except (ValueError,TypeError,OverflowError)as exc:self.stats['pending']+=1;return SourceChange(d.epoch,None,d.source_seal,'source_committed_memory_pending',d.affected,self._pending_operations,str(exc))
        result=SourceChange(x.epoch,x.generation,x.source_seal,'source_and_memory_current',d.affected,self._pending_operations,None);self._pending_operations=();return result
    def allocation(self):
        m=self.issued.memory;a=combined_cost(m,self.incidence,self.issued.root if self.pending is None else self.pending.root);return a|dict(transport=dict(self.stats),cache=self.cache.accounting(),pending=self.pending is not None,retained_heap=heap(self),modular_basis=self.basis.accounting()if self.basis else {},planner=self.meta.accounting())
