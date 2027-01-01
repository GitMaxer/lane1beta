"""Fixed detached shared codec gate. Reuses sole owner/source CAS and directory.
No monkey-patching shared TYPES; no retained raw M or source content cache.
"""
from dataclasses import dataclass,field
from collections import defaultdict
from types import MappingProxyType
from ..hkb.contract import require
from ..hkb.body import KnowledgeBody
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Gate,Incidence,Pending
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor,lookup,seal,apply
from ..purple_compact_sole_jan01.gate import initial_descriptors,source_cost
from .codec import Policy,Memory,Page,GeometryCache,dictionary,pages_for,refs,pack_slots,canonical

def match(field,source,policy):
    return _same_field(field,source) and (not policy.lattice_bits or field.rows==tuple((i,l,canonical(p,policy))for i,l,p in source.rows))
def source(owner,k,s):
    f=factual(owner,_probe(k));require(f.evidence.status=='observed'and f.paired.rows and Slot.from_facts(k,f)==s,'unqualified source acquisition')
    return f.paired
def cost(m,incidence,root):
    a=m.allocation();s=source_cost(m.owner,incidence,root);pins=8*len(m.pages)+128
    return dict(s,m_wire=a['total'],m=a,authority_page_pins=pins,combined=s['total']+a['total']+pins)
def prune(pages,d,policy,cache):
    # A template remains only if at least one current exact numeric anchor
    # exists (ID referenced without residual). If last anchor vanishes, all
    # pages referencing it are recoded from their existing numeric M before
    # dropping it. No old source or revoked field used to repair.
    use,anchors=refs(pages,policy);remove={i for i,_ in d if anchors[i]==0}
    if not remove:return pages,d,0
    keep=tuple((i,p)for i,p in d if i not in remove);out=[];recode=0
    for p in pages:
        ids,_,_=p.metadata(policy)
        if set(ids)&remove:
            f=p.decode(policy,d,cache);require(f is not None,'old residual decode failed')
            out.extend(pack_slots(p.slots,f,policy,keep,cache));recode+=1
        else:out.append(p)
    # Removal may cause assignments to move to a previously retained
    # template; every retained template still has its exact source anchor.
    use,anchors=refs(out,policy);require(all(anchors[i]>0 for i,_ in keep),'anchor cascade')
    return tuple(out),keep,recode
def bootstrap(owner,policy,root,cache):
    slots=tuple(Slot(k,int(m,16),p)for k,(m,p)in sorted(records(root).items()));fields={s.key:source(owner,s.key,s)for s in slots}
    d=dictionary(fields,policy);pages=pages_for(slots,fields,policy,d,cache);pages,d,recode=prune(pages,d,policy,cache)
    return Memory.assemble(owner,policy,owner._atlas.epoch,d,pages),dict(source_fetch=len(fields),rebased=recode)
def revise(old,root,affected,cache):
    m=old.memory;expected=records(root);slots={k:Slot(k,int(v[0],16),v[1])for k,v in expected.items()};known=set();kept=[];build=[];fetch=0;decoded_fields={};changed=0
    # Only authoritative changed slots are source-fetched; unaffected slots
    # on changed pages are decoded from numeric M, not source-substituted.
    for p in m.pages:
        survivors=tuple(slots[s.key]for s in p.slots if s.key in slots);known.update(s.key for s in survivors)
        if survivors==p.slots:kept.append(p);continue
        changed+=1
        if not survivors:continue
        oldf=p.decode(m.policy,m.templates,cache);require(oldf is not None,'unrecoverable prior page')
        for s in survivors:
            if s in p.slots:decoded_fields[s.key]=oldf[s.key]
            else:
                require(s.key in affected,'source declared delta mismatch');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
        build.extend(pack_slots(survivors,decoded_fields,m.policy,m.templates,cache))
    new=tuple(s for k,s in sorted(slots.items())if k not in known)
    for s in new:
        require(s.key in affected,'new source omitted delta');decoded_fields[s.key]=source(m.owner,s.key,s);fetch+=1
    build.extend(pages_for(new,decoded_fields,m.policy,m.templates,cache))
    pages,d,rebase=prune(tuple(kept)+tuple(build),m.templates,m.policy,cache)
    return Memory.assemble(m.owner,m.policy,m.owner._atlas.epoch,d,pages),dict(source_fetch=fetch,changed_pages=changed,rebased=rebase,retired_templates=len(m.templates)-len(d),initial_reuse=len(kept))
def verify(m,root,count,cache,prior=None,pins=None):
    require(type(m)is Memory and m.current()and m.content_current()and len(m._index)==count,'malformed or incomplete candidate')
    inv=records(root);expected={s.key:descriptor(s)for p in m.pages for s in p.slots};require(inv==expected,'source omitted or replaced slot')
    oldpins={} if pins is None else pins;oldtemplates={}if prior is None else dict(prior.memory.templates);newtemplates=dict(m.templates)
    if prior is not None:
        require(prior.memory.content_current()and prior.pages is prior.memory.pages and prior.generation==prior.memory.generation,'altered prior M')
    new={};checked=reused=0
    for p in m.pages:
        ids,_,_=p.metadata(m.policy);needed=set(ids)-{0}
        if id(p)in oldpins and oldpins[id(p)][0]is p and oldpins[id(p)][1]==p.seal and all(oldtemplates.get(i)==newtemplates.get(i)for i in needed):
            reused+=1
        else:
            fields=p.decode(m.policy,m.templates,cache);require(fields is not None and set(fields)=={s.key for s in p.slots},'unrecoverable candidate')
            for s in p.slots:
                f=source(m.owner,s.key,s);require(match(fields[s.key],f,m.policy),'changed source content');checked+=1
        new[id(p)]=(p,p.seal)
    return new,dict(verification_fact_reads=checked,reused_pages=reused,changed_pages=len(m.pages)-reused)
@dataclass(frozen=True)
class Issued:
    gate:object
    memory:Memory
    epoch:int
    root:object
    count:int
    generation:str
    pages:tuple
    source_seal:str
    metrics:object
    def current(self):
        g=self.gate;m=self.memory
        try:return g.issued is self and g.pending is None and g.guard.current()and self.epoch==g.guard.epoch==m.epoch and m.owner is g.owner and m.policy==g.policy and m.pages is self.pages and m.generation==self.generation and self.source_seal==seal(self.root)and g._source_root is self.root and len(m._index)==self.count and m.content_current()
        except (ValueError,TypeError,AttributeError):return False
    def read_batch(self,keys):
        require(type(keys)is tuple and 1<=len(keys)<=256,'bounded query')
        if not self.current():return tuple(('stale_or_pending',None)for _ in keys)
        m=self.memory;groups=defaultdict(list);out=[('missing',None)for _ in keys]
        for i,k in enumerate(keys):
            if k in m._index:groups[m._index[k]].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];f=p.decode(m.policy,m.templates,self.gate.cache)
            if f is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    s=slots[k];fact=factual(m.owner,_probe(k));ok=fact.evidence.status=='observed'and fact.paired.rows and Slot.from_facts(k,fact)==s and descriptor(s)==lookup(self.root,k)and match(f[k],fact.paired,m.policy)
                    checked[k]=('recovered',f[k])if ok else('interference',None)
                out[i]=checked[k]
        return tuple(out)if self.current()else tuple(('stale_or_pending',None)for _ in keys)
class SharedGate(Gate):
    def __init__(self,owner,policy,combined_budget,cache_budget=2<<20):
        require(type(owner)is KnowledgeBody and type(policy)is Policy and all(p in owner.roles for p in policy.predicates)and type(combined_budget)is int and combined_budget>0,'explicit codec owner')
        self.owner=owner;self.policy=policy;self.predicates=policy.predicates;self.combined_budget=combined_budget;self.cache=GeometryCache(cache_budget if policy.carrier=='geo'else 0)
        epoch=owner._atlas.epoch;inc=Incidence(owner);expected,n=initial_descriptors(owner,inc,policy);root,_=apply(None,expected)
        m,s=bootstrap(owner,policy,root,self.cache);pins,v=verify(m,root,len(expected),self.cache)
        require(cost(m,inc,root)['combined']<=combined_budget and epoch==owner._atlas.epoch,'bootstrap cap')
        self.incidence=inc;self.guard=OwnerGuard(owner);self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins
        self.issued=Issued(self,m,epoch,root,len(expected),m.generation,m.pages,seal(root),MappingProxyType(s|v));require(self.issued.current(),'bootstrap changed')
    def allocation(self):
        m=self.issued.memory;a=cost(m,self.incidence,self.issued.root if self.pending is None else self.pending.root)
        if self.pending is not None:
            # Charge unique retired source directory nodes during pending.
            def walk(r):
                if r is not None:yield r;yield from walk(r.left);yield from walk(r.right)
            from ..hkb.contract import encode
            new={id(n)for n in walk(self.pending.root)};extra=sum(32+(len(encode(n.value.records))if n.value is not None else 0)for n in walk(self.issued.root)if id(n)not in new);a['pending_prior_root_extra']=extra;a['combined']+=extra
        return a|dict(cache=self.cache.accounting())
    def build_candidate(self,d):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'stale pending')
        return revise(self.issued,d.root,d.affected,self.cache)
    def issue(self,candidate,d,*,budget=None):
        require(type(d)is Pending and d is self.pending and d.prior is self.issued and self.guard.current()and d.epoch==self.guard.epoch,'forged delta')
        m,stats=candidate;require(type(m)is Memory and m.owner is self.owner and m.policy==self.policy and m.epoch==d.epoch,'foreign codec')
        require(self.issued.root is self._source_root and self.issued.source_seal==seal(self.issued.root),'altered old root')
        cap=self.combined_budget if budget is None else budget;require(type(cap)is int and cap==self.combined_budget,'immutable combined cap')
        pins,v=verify(m,d.root,d.count,self.cache,self.issued,self._page_pins);require(cost(m,self.incidence,d.root)['combined']<=cap,'combined hard cap')
        require(self.guard.current()and m.current()and m.content_current(),'source changed during issue')
        new=Issued(self,m,d.epoch,d.root,d.count,m.generation,m.pages,seal(d.root),MappingProxyType(dict(d.metrics)|stats|v))
        self.issued=new;self._page_pins=pins;self._source_root=d.root;self.pending=None;require(new.current(),'issue changed');return new
