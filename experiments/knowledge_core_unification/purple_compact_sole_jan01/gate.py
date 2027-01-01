"""Sole compact numeric M under existing exclusive source transaction protocol.

No monkey-patch of TYPES. Gate source transactions (prepare/cancel/commit),
OwnerGuard, Incidence, directory tree and Pending are reused verbatim.
Only initial codec admission and final candidate issuance are specialized.
"""
from dataclasses import dataclass,asdict,field
from hashlib import sha256
from types import MappingProxyType
from collections import defaultdict
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,Observation,encode,require
from ..hkb.superposition import Slot,_probe,address
from ..hkb.joint import factual
from ..hkb.content_search import distance
from ..hkb.affine_capacity import _valid_key
from ..hkb.compact_batch import FactorCache,factor_decode
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.issuance import Gate,Incidence,Write,Revoke,Pending
from ..purple_hkb_delta_issuance_jan01.guard import OwnerGuard
from ..purple_hkb_delta_issuance_jan01.directory import records,descriptor,apply,seal,lookup
from ..purple_delta_source_20270101.persistent import nodes
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_public_interface_jan01.interface import ReadFrame,ProposalFrame,SourceChange
from .carrier import CompactM,CodecPolicy,page_valid,digest,materialize

def source_cost(owner,incidence,root):
    source=len(owner.dumps())
    directory_bytes=len(encode(sorted(records(root).items())))+32*nodes(root)
    inc=incidence
    incidence_bytes=len(encode([[(k,sorted(v.items()))for k,v in sorted(inc.postings.items())],
                                [(e,sorted(v.items()))for e,v in sorted(inc.events.items())],
                                [(e,sorted(v))for e,v in sorted(inc.sources.items())]]))
    return dict(source_journal=source,source_directory=directory_bytes,incidence=incidence_bytes,total=source+directory_bytes+incidence_bytes)
def combined_cost(memory,incidence,root):
    a=memory.allocation();s=source_cost(memory.owner,incidence,root);pins=8*len(memory.pages)+128 # reference indices to existing M page seals, not duplicate digests
    return dict(s,m_wire=a['total'],m_payload=a['payload'],m_directory=a['directory'],m_generation_epoch=a['generation_and_epoch'],authority_page_pins=pins,combined=s['total']+a['total']+pins,pages=a['pages'],slots=a['slots'])

def initial_descriptors(owner,incidence,policy):
    result={};reads=0
    for prefix in sorted(incidence.postings):
        pred,role=prefix[3:5]
        if pred not in policy.predicates:continue
        left,right=owner.roles[pred]
        require(role in (left,right),'source orientation')
        key=prefix+(right if role==left else left,)
        f=factual(owner,_probe(key));reads+=1
        if f.paired.rows:
            require(f.evidence.status=='observed','unqualified source')
            result[key]=descriptor(Slot.from_facts(key,f))
    return result,reads

def verify(memory,root,count,prior=None,old_pins=None):
    """Exact source-complete geometry gate: old trusted page pins + changed
    complete fields; transient directory root must equal existing source root.
    """
    require(type(memory)is CompactM and memory.current()and memory.content_current(),'malformed compact candidate')
    owner=memory.owner;policy=memory.policy;pages=memory.pages
    require(len(memory._index)==count,'incomplete source inventory count')
    old={} if prior is None else old_pins
    removed={};adds={};new_pins={};verified=0;new_pages=0;n=0
    if prior is not None:
        require(prior.memory.content_current() and prior.pages is prior.memory.pages and prior.generation==prior.memory.generation,'altered prior compact M')
        ids={id(p)for p in pages}
        for pid,(p,proof)in old.items():
            require(page_valid(p,owner,policy)and p.seal==proof,'old compact page altered')
            if pid not in ids:
                for s in p.slots:removed[s.key]=None
        remaining,n=apply(prior.root,removed)
    else:remaining=None
    for p in pages:
        if id(p)in old:
            require(old[id(p)][0]is p and old[id(p)][1]==p.seal,'old compact page pin');new_pins[id(p)]=(p,p.seal);continue
        decoded=factor_decode(p,None);new_pages+=1
        require(type(decoded)is dict and decoded.keys()=={s.key for s in p.slots},'unrecoverable compact page')
        for s in p.slots:
            d=descriptor(s);require(s.key not in adds and lookup(remaining,s.key)is None and lookup(root,s.key)==d,'foreign, stale or duplicate compact slot')
            f=factual(owner,_probe(s.key));verified+=1
            require(f.evidence.status=='observed' and f.paired.rows and Slot.from_facts(s.key,f)==s and _same_field(decoded[s.key],f.paired),'suppressed or replaced compact source field')
            adds[s.key]=d
        new_pins[id(p)]=(p,p.seal)
    derived,nn=apply(remaining,adds)
    require(seal(derived)==seal(root),'incomplete source inventory')
    return new_pins,dict(verification_fact_reads=verified,changed_pages=new_pages,reused_pages=len(pages)-new_pages,directory_nodes=n+nn)

@dataclass(frozen=True)
class CompactIssued:
    gate:object
    memory:CompactM
    epoch:int
    root:object
    count:int
    generation:str
    pages:tuple
    source_seal:str
    metrics:object
    def current(self):
        g=self.gate;m=self.memory
        try:return (g.issued is self and g.pending is None and g.guard.current()and self.epoch==g.guard.epoch==m.epoch and m.owner is g.owner
                    and m.policy==g.policy and m.generation==self.generation and m.pages is self.pages and self.source_seal==seal(self.root)
                    and g._source_root is self.root and len(m._index)==self.count and m.current()and m.content_current())
        except (ValueError,TypeError,AttributeError):return False
    def read_batch(self,keys,cache=None):
        require(type(keys)is tuple and 0<len(keys)<=256 and (cache is None or type(cache)is FactorCache),'bounded batch/cache')
        if not self.current():return tuple(('stale_or_pending',None)for _ in keys)
        groups=defaultdict(list);out=[('missing',None)for _ in keys];m=self.memory
        for i,k in enumerate(keys):
            if _valid_key(k):
                pid=m._index.get(k)
                if pid is not None:groups[pid].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];decoded=factor_decode(p,cache)if page_valid(p,m.owner,m.policy)else None
            if decoded is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    f=factual(m.owner,_probe(k));slot=slots.get(k)
                    ok=slot is not None and f.evidence.status=='observed'and f.paired.rows and descriptor(slot)==lookup(self.root,k)and Slot.from_facts(k,f)==slot and k in decoded and _same_field(decoded[k],f.paired)
                    checked[k]=('recovered',decoded[k])if ok else ('interference',None)
                out[i]=checked[k]
        return tuple(out)if self.current()else tuple(('stale_or_pending',None)for _ in keys)

class CompactGate(Gate):
    """Research-only sole-M admission; inherited source mutation CAS."""
    def __init__(self,owner,policy,combined_budget):
        require(type(owner)is KnowledgeBody and type(policy)is CodecPolicy and all(p in owner.roles for p in policy.predicates),'typed owner/codec')
        require(type(combined_budget)is int and 0<combined_budget<=2**31,'combined hard budget')
        epoch=owner._atlas.epoch
        # Full exact source audit BEFORE installing mutation guard. Invalid
        # initial budget/codec leaves the original owner usable and unguarded.
        incidence=Incidence(owner);expected,reads=initial_descriptors(owner,incidence,policy);root,n=apply(None,expected)
        memory=materialize(owner,policy,root)
        pins,metrics=verify(memory,root,len(expected));cost=combined_cost(memory,incidence,root)
        require(epoch==owner._atlas.epoch and cost['combined']<=combined_budget,'bootstrap budget or concurrent source')
        self.owner=owner;self.predicates=policy.predicates;self.policy=policy;self.combined_budget=combined_budget
        self.incidence=incidence;self.guard=OwnerGuard(owner)
        self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins
        self.issued=CompactIssued(self,memory,epoch,root,len(expected),memory.generation,memory.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**incidence.metrics)))
        self._pending_operations=()
        require(self.issued.current(),'bootstrap source changed')
    def allocation(self):
        if self.pending is None:return combined_cost(self.issued.memory,self.incidence,self.issued.root)
        # During pending the old M is retired but physically retained. Model
        # the pending root plus unique prior tree nodes/leaf descriptors;
        # shared path-copy nodes are not double-charged.
        a=combined_cost(self.issued.memory,self.incidence,self.pending.root)
        def walk(root):
            if root is None:return
            yield root
            yield from walk(root.left);yield from walk(root.right)
        now={id(n)for n in walk(self.pending.root)}
        old=[n for n in walk(self.issued.root)if id(n)not in now]
        extra=sum(32+(len(encode(n.value.records))if n.value is not None else 0)for n in old)
        return a|dict(pending_prior_root_extra=extra,combined=a['combined']+extra)

    def build_candidate(self,delta,*,rebuild=False):
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'unqualified pending source')
        return materialize(self.owner,self.policy,delta.root,self.issued.memory,rebuild=rebuild)
    def issue(self,candidate,delta,*,budget=None):
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'forged or stale source delta')
        require(type(candidate)is CompactM and candidate.owner is self.owner and candidate.policy==self.policy and candidate.epoch==delta.epoch,'foreign compact codec/owner')
        require(self.issued.root is self._source_root and self.issued.source_seal==seal(self.issued.root),'altered old authoritative root')
        cap=self.combined_budget if budget is None else budget
        require(type(cap)is int and 0<cap<=2**31,'combined hard budget')
        pins,metrics=verify(candidate,delta.root,delta.count,self.issued,self._page_pins)
        cost=combined_cost(candidate,self.incidence,delta.root)
        require(cost['combined']<=cap,'combined hard budget exceeded')
        require(self.guard.current()and self.guard.epoch==delta.epoch and candidate.current()and candidate.content_current(),'changed source during compact issue')
        result=CompactIssued(self,candidate,delta.epoch,delta.root,delta.count,candidate.generation,candidate.pages,seal(delta.root),MappingProxyType(dict(delta.metrics,**metrics)))
        self.issued=result;self._source_root=delta.root;self._page_pins=pins;self.pending=None;self.combined_budget=cap
        return result
    def _state(self):
        require(self.guard.current(),'owner changed outside issued interface')
        live=self.issued.current();return (self.owner._atlas.epoch,self.issued.generation if live else None,seal(self.issued.root if live else self.pending.root)if live or self.pending is not None else None)
    def write(self,operations):
        require(type(operations)is tuple and 0<len(operations)<=64 and all(type(o)in (Write,Revoke)for o in operations),'explicit source operations')
        proofs=[]
        for op in operations:
            if type(op)is Write:
                row=Observation.parse(op.packet,self.owner.parameters);proofs.append(('write',row.source,row.revision,row.group,sha256(op.packet).hexdigest(),op.expected_prior))
            else:proofs.append(('revoke',op.receipt))
        p=self.prepare(self.issued,operations);self.commit(p);self._pending_operations=tuple(proofs)
        return self.resume()
    def resume(self,*,budget=None):
        p=self.pending;require(type(p)is Pending and self.guard.current(),'no current pending source')
        try:
            new=self.build_candidate(p);issued=self.issue(new,p,budget=budget)
            result=SourceChange(issued.epoch,issued.generation,issued.source_seal,'source_and_memory_current',p.affected,self._pending_operations)
            self._pending_operations=();return result
        except (ValueError,TypeError,OverflowError)as exc:
            return SourceChange(p.epoch,None,p.source_seal,'source_committed_memory_pending',p.affected,self._pending_operations,str(exc))
    def read(self,packet):
        q=Query.parse(packet);epoch,gen,pin=self._state();f=factual(self.owner,q)
        facts=asdict(f.evidence)|{'micro_mask':hex(f.micro_mask),'level_mask':hex(f.level_mask),'conflict_mask':hex(f.conflict_mask),'insufficient_mask':hex(f.insufficient_mask),'known_levels':f.levels}
        geometry=dict(status='pending_memory' if self.pending else 'unavailable',address=None,levels=(),relations=(),proof=None)
        if gen is not None and not q.uncertain and len(q.orientations)==1:
            k=address(q);status,decoded=self.issued.read_batch((k,))[0]
            if status=='recovered' and (not f.paired.rows or not _same_field(decoded,f.paired)):status='interference';decoded=None
            geometry['status']=status
            if status=='recovered':
                slot=Slot.from_facts(k,f);geometry.update(address=k,levels=tuple((i,l)for i,l,_ in decoded.rows),relations=tuple((i,v)for i,_,v in decoded.rows),proof=slot.proof)
        require(self._state()==(epoch,gen,pin),'source changed during read')
        return ReadFrame(self.owner._owner.namespace,epoch,gen,pin,sha256(packet).hexdigest(),facts,geometry,dict(status=f.evidence.status,unknown_mask=hex(f.unknown_mask),confidence=None))
    def propose(self,routes,*,top_k=4,max_pages=64,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5,cache=None):
        require(type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'typed routes')
        require(type(top_k)is int and 1<=top_k<=16 and type(max_pages)is int and 1<=max_pages<=256,'bounded query')
        require(all(type(x)in (int,float)and 0<=x<=1 for x in (min_coverage,min_margin,max_score,level_weight))and(cache is None or type(cache)is FactorCache),'bounded metric/cache')
        epoch,gen,pin=self._state();req=sha256(encode([tuple(r.wire()for r in routes),top_k,max_pages,min_coverage,min_margin,max_score,level_weight,epoch,pin,gen])).hexdigest();e=error_bound(level_weight)
        def finish(status,out=(),selected=None,count=0):return ProposalFrame(self.owner._owner.namespace,epoch,gen,pin,req,status,tuple(out),selected,count,e)
        if gen is None:return finish('pending_memory')
        m=self.issued.memory;groups={};out=[None]*len(routes);union={}
        for ri,r in enumerate(routes):
            roles=self.owner.roles.get(r.predicate)
            if not r.cue.rows or roles is None or (r.from_role,r.to_role)not in (roles,roles[::-1])or r.predicate not in m.predicates:
                out[ri]=dict(status='unqualified',hits=(),eligible=0,candidate=None);continue
            groups[ri]=[];prefix=(*r.location,r.predicate,r.from_role)
            for i,p in enumerate(m.pages):
                overlaps=[s for s in p.slots if s.key[:5]==prefix and s.key[6]==r.to_role and s.mask&r.cue.mask]
                if overlaps:
                    union.setdefault(i,{})[ri]=[s for s in overlaps if (s.mask&r.cue.mask).bit_count()/len(r.cue.rows)>=min_coverage]
                    if len(union)>max_pages:return finish('budget')
        for i,rows in sorted(union.items()):
            if not any(rows.values()):continue
            p=m.pages[i];decoded=factor_decode(p,cache)if page_valid(p,self.owner,m.policy)else None
            if decoded is None:return finish('interference')
            checked={}
            for ri,slots in rows.items():
                for slot in slots:
                    if slot.key not in checked:
                        f=factual(self.owner,_probe(slot.key))
                        if not f.paired.rows or f.evidence.status!='observed'or Slot.from_facts(slot.key,f)!=slot or descriptor(slot)!=lookup(self.issued.root,slot.key)or not _same_field(decoded[slot.key],f.paired):return finish('interference')
                        checked[slot.key]=f
                    score,coverage,n=distance(routes[ri].cue,decoded[slot.key],level_weight)
                    groups[ri].append(dict(address=slot.key,distance=score,coverage=coverage,support=n,pins=checked[slot.key].evidence.pins,proof=slot.proof))
        candidates=[];uncertain=False
        for ri,hits in groups.items():
            hits.sort(key=lambda h:(h['distance'],-h['coverage'],h['address']));status='unknown';selected=None
            if hits:
                best=hits[0]['distance'];gap=hits[1]['distance']-best if len(hits)>1 else float('inf')
                if best-e<=max_score<best+e:status='numerical_abstain'
                elif best>max_score:status='distance_abstain'
                elif gap<=max(min_margin,1e-8):status='ambiguous'
                elif gap<=max(min_margin,1e-8)+2*e:status='numerical_abstain'
                else:status='candidate_only';selected=hits[0]['address'];candidates.append((ri,selected))
            if status in ('ambiguous','numerical_abstain'):uncertain=True
            out[ri]=dict(status=status,hits=tuple(hits[:top_k]),eligible=len(hits),candidate=selected)
        require(self._state()==(epoch,gen,pin),'source changed during proposal')
        if any(o['status']=='unqualified'for o in out):status='unqualified'
        elif uncertain or len(candidates)>1:status='ambiguous'
        elif len(candidates)==1:status='candidate_only'
        elif all(o['status']=='unknown'for o in out):status='unknown'
        else:status='distance_abstain'
        return finish(status,out,candidates[0]if status=='candidate_only'else None,len(union))
    def verify_read(self,prior,packet):
        if type(prior)is not ReadFrame:return False
        try:return prior==self.read(packet)
        except (ValueError,TypeError,AttributeError):return False
    def verify_proposal(self,prior,routes,**policy):
        if type(prior)is not ProposalFrame or prior.status in ('interference','pending_memory','budget'):return False
        try:return prior==self.propose(routes,**policy)
        except (ValueError,TypeError,AttributeError):return False
