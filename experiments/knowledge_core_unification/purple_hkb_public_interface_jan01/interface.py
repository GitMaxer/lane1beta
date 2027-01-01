"""Detached HKB common source/read interface, no neural write permission.

Read facts from registered source authority separately from recovered geometry.
A source commit may precede successful memory allocation: this is represented
as explicit pending, never by passing a stale prior M. Query proposals carry
independent route resonances and proof metadata, not answer tokens/logits.
"""
from dataclasses import dataclass,asdict,field
from hashlib import sha256
from ..hkb.contract import Query,Observation,encode,require
from ..hkb.joint import factual
from ..hkb.superposition import address,Slot,_probe
from ..hkb.content_search import distance
from ..purple_hkb_complete_issuance_jan01.complete import _blocks,_same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.issuance import Gate,Write,Revoke
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route

@dataclass(frozen=True)
class ReadFrame:
    owner:str
    epoch:int
    generation:str|None
    source_directory:str|None
    request_sha:str
    factual:dict
    geometry:dict
    uncertainty:dict
    version:str='hkb.source-read.v1'
    execution_permitted:bool=field(default=False,init=False)
    proposal_authority:bool=field(default=False,init=False)
    def wire(self):return encode(asdict(self))

@dataclass(frozen=True)
class ProposalFrame:
    owner:str
    epoch:int
    generation:str|None
    source_directory:str|None
    request_sha:str
    status:str
    routes:tuple
    selected:tuple|None
    pages_checked:int
    numerical_bound:float
    version:str='hkb.resonances.v1'
    execution_permitted:bool=field(default=False,init=False)
    source_authority:bool=field(default=False,init=False)
    def wire(self):return encode(asdict(self))

@dataclass(frozen=True)
class SourceChange:
    source_epoch:int
    generation:str|None
    source_directory:str
    status:str
    changed_addresses:tuple
    operations:tuple=()
    reason:str|None=None
    version:str='hkb.source-change.v1'
    execution_permitted:bool=field(default=False,init=False)


class BodyInterface:
    def __init__(self,memory,owner):
        self.gate=Gate(memory,owner);self.owner=owner;self._pending_operations=()
    def _namespace(self):return self.owner._owner.namespace
    def _source_ready(self):
        require(self.gate.guard.current(),'owner changed outside issued interface')
    def _state(self):
        live=self.gate.issued.current();g=self.gate;epoch=self.owner._atlas.epoch
        return epoch,(g.issued.generation if live else None),seal(g.issued.root if live else g.pending.root) if live or g.pending is not None else None
    def read(self,packet):
        self._source_ready();q=Query.parse(packet);epoch,gen,pin=self._state()
        f=factual(self.owner,q)
        facts=asdict(f.evidence)|{'micro_mask':hex(f.micro_mask),'level_mask':hex(f.level_mask),'conflict_mask':hex(f.conflict_mask),'insufficient_mask':hex(f.insufficient_mask),'known_levels':f.levels}
        geometry=dict(status='pending_memory' if self.gate.pending else 'unavailable',address=None,levels=(),relations=(),proof=None)
        if gen is not None and not q.uncertain and len(q.orientations)==1:
            k=address(q);status,decoded=self.gate.issued.memory.recover(k)
            if status=='recovered' and (not f.paired.rows or not _same_field(decoded,f.paired)):
                status='interference';decoded=None
            geometry['status']=status
            if status=='recovered':
                slot=Slot.from_facts(k,f)
                geometry.update(address=k,levels=tuple((i,l) for i,l,_ in decoded.rows),relations=tuple((i,v) for i,_,v in decoded.rows),proof=slot.proof)
        self._source_ready();require(self._state()==(epoch,gen,pin),'source changed during read')
        return ReadFrame(self._namespace(),epoch,gen,pin,sha256(packet).hexdigest(),facts,geometry,dict(status=f.evidence.status,unknown_mask=hex(f.unknown_mask),confidence=None))
    def write(self,operations):
        require(type(operations)is tuple and 1<=len(operations)<=64 and all(type(o) in (Write,Revoke) for o in operations),'external observation or explicit revoke only')
        self._source_ready();g=self.gate;require(g.issued.current(),'memory pending or stale')
        proofs=[]
        for op in operations:
            if type(op)is Write:
                row=Observation.parse(op.packet,self.owner.parameters)
                proofs.append(('write',row.source,row.revision,row.group,sha256(op.packet).hexdigest(),op.expected_prior))
            else:proofs.append(('revoke',op.receipt))
        plan=g.prepare(g.issued,operations);pending=g.commit(plan)
        self._pending_operations=tuple(proofs)
        return self.resume()
    def resume(self):
        g=self.gate;pending=g.pending
        require(pending is not None and g.guard.current(),'no current pending source transaction')
        try:
            new=g.issued.memory.refresh();issued=g.issue(new,pending)
            result=SourceChange(issued.epoch,issued.generation,seal(issued.root),'source_and_memory_current',pending.affected,self._pending_operations)
            self._pending_operations=()
            return result
        except (ValueError,TypeError,OverflowError) as exc:
            # Authoritative source has already advanced. A budget/codec failure
            # leaves old M retired; report committed source and pending geometry.
            return SourceChange(pending.epoch,None,pending.source_seal,'source_committed_memory_pending',pending.affected,self._pending_operations,str(exc))
    def propose(self,routes,*,top_k=4,max_pages=64,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
        self._source_ready();epoch,gen,pin=self._state()
        require(type(routes)is tuple and 1<=len(routes)<=16 and all(type(route)is Route for route in routes),'typed routes')
        require(type(top_k)is int and 1<=top_k<=16 and type(max_pages)is int and 1<=max_pages<=256,'bounded query')
        require(all(type(x) in (int,float) and 0<=x<=1 for x in (min_coverage,min_margin,max_score,level_weight)),'bounded metric')
        req=sha256(encode([tuple(r.wire() for r in routes),top_k,max_pages,min_coverage,min_margin,max_score,level_weight,epoch,pin,gen])).hexdigest()
        e=error_bound(level_weight)
        def finish(status,out=(),selected=None,count=0):return ProposalFrame(self._namespace(),epoch,gen,pin,req,status,tuple(out),selected,count,e)
        if gen is None:return finish('pending_memory')
        m=self.gate.issued.memory;groups={};out=[None]*len(routes);union={}
        for ri,r in enumerate(routes):
            roles=self.owner.roles.get(r.predicate)
            if not r.cue.rows or roles is None or (r.from_role,r.to_role) not in (roles,roles[::-1]) or r.predicate not in m.predicates:
                out[ri]=dict(status='unqualified',hits=(),eligible=0,candidate=None);continue
            groups[ri]=[];prefix=(*r.location,r.predicate,r.from_role)
            for i,page in enumerate(_blocks(m)):
                overlaps=[s for s in page.slots if s.key[:5]==prefix and s.key[6]==r.to_role and s.mask&r.cue.mask]
                if overlaps:
                    union.setdefault(i,{})[ri]=[s for s in overlaps if (s.mask&r.cue.mask).bit_count()/len(r.cue.rows)>=min_coverage]
                    if len(union)>max_pages:return finish('budget')
        for i,rows in sorted(union.items()):
            if not any(rows.values()):continue
            page=_blocks(m)[i];decoded=page.unbind(m.seed)
            if decoded is None:return finish('interference')
            checked={}
            for ri,slots in rows.items():
                for slot in slots:
                    if slot.key not in checked:
                        f=factual(self.owner,_probe(slot.key))
                        if not f.paired.rows or Slot.from_facts(slot.key,f)!=slot or not _same_field(decoded[slot.key],f.paired):return finish('interference')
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
        self._source_ready();require(self._state()==(epoch,gen,pin),'source changed during proposal')
        if any(o['status']=='unqualified' for o in out):status='unqualified'
        elif uncertain or len(candidates)>1:status='ambiguous'
        elif len(candidates)==1:status='candidate_only'
        elif all(o['status']=='unknown' for o in out):status='unknown'
        else:status='distance_abstain'
        return finish(status,out,candidates[0] if status=='candidate_only' else None,len(union))

    def verify_read(self,prior,packet):
        if type(prior)is not ReadFrame:return False
        try:return prior==self.read(packet)
        except (ValueError,TypeError,AttributeError):return False

    def verify_proposal(self,prior,routes,**policy):
        if type(prior)is not ProposalFrame or prior.status in ('interference','pending_memory','budget'):return False
        try:return prior==self.propose(routes,**policy)
        except (ValueError,TypeError,AttributeError):return False
