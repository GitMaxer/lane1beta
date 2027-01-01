"""Public-wire-compatible read/proposal adapter, detached current issuance."""
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter
from collections import defaultdict
from ..hkb.contract import Query,encode,require
from ..hkb.joint import factual
from ..hkb.superposition import address,Slot
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.directory import seal,descriptor
from ..purple_hkb_public_interface_jan01.interface import ReadFrame,ProposalFrame
from ..purple_shared_basis_jan01.gate import Issued,match
from .certificate import TYPES,audit,validate_issue,certified_decode
from .query import Request,Batch,proposal_batch

class Adapter:
    def __init__(self,gate,cache=None,*,selective=True,certificate_cap=64<<10,work_cap=4<<20):
        require(type(gate)in TYPES and type(selective)is bool and type(certificate_cap)is int and 0<certificate_cap<=1<<20,'typed adapter')
        self.gate=gate;self.cache=cache;self.selective=selective;self.certificate_cap=certificate_cap;self.work_cap=work_cap;self._certificate=None;self.last_audit={}
    def refresh(self):
        if not self.selective:return {}
        x=self.gate.issued
        if not x.current():return dict(status='pending_memory')
        return self._refresh_current(x)
    def _refresh_current(self,x):
        if not self.selective:return {}
        c=self._certificate
        if c is not None and c.matches(x):return dict(status='reused',ms=0.,source_fact_reads=0,decoded_pages=0,reused_pages=len(c.pages),bytes=c.bytes(),budget=self.certificate_cap)
        new,stats=audit(x,self.cache,c,self.certificate_cap);self._certificate=new;self.last_audit=stats
        return stats
    def _state(self):
        g=self.gate;x=g.issued;require(g.guard.current(),'owner changed outside issued interface')
        live=x.current();return (g.owner._atlas.epoch,x.generation if live else None,x.source_seal if live else g.pending.source_seal if g.pending else None)
    def propose_batch(self,requests):
        require(type(requests)is tuple and 1<=len(requests)<=8 and all(type(q)is Request for q in requests)and sum(len(q.routes)for q in requests)<=32,'bounded batch')
        g=self.gate;x=g.issued;epoch,gen,pin=self._state()
        if gen is None:
            return Batch(tuple(ProposalFrame(g.owner._owner.namespace,epoch,None,pin,sha256(encode([*q.wire(),epoch,pin,None])).hexdigest(),'pending_memory',(),None,0,error_bound(q.level_weight))for q in requests),dict(decoded_pages=0,source_fact_reads=0,eligible_scores=0,ms=0.))
        try:auditstats=self._refresh_current(x)
        except (ValueError,TypeError,AttributeError) as exc:
            status='budget'if str(exc)=='certificate budget'else'interference'
            return Batch(tuple(ProposalFrame(g.owner._owner.namespace,epoch,gen,pin,sha256(encode([*q.wire(),epoch,pin,gen])).hexdigest(),status,(),None,0,error_bound(q.level_weight))for q in requests),dict(decoded_pages=0,source_fact_reads=0,eligible_scores=0,ms=0.))
        out=proposal_batch(x,requests,self.cache,self._certificate if self.selective else None,work_cap=self.work_cap)
        return Batch(out.frames,out.stats|dict(audit=auditstats))
    def propose(self,routes,**kwargs):return self.propose_batch((Request(routes,**kwargs),)).frames[0]
    def read_packets(self,packets):
        require(type(packets)is tuple and 1<=len(packets)<=64 and all(type(p)is bytes for p in packets),'bounded read batch')
        g=self.gate;x=g.issued;epoch,gen,pin=self._state();owner=g.owner;t=perf_counter();stats=dict(decoded_pages=0,source_fact_reads=0,reads=len(packets),proof_mode='selective'if self.selective else'all')
        qs=[Query.parse(p)for p in packets];facts={};fs=[]
        for p,q in zip(packets,qs,strict=True):
            if p not in facts:facts[p]=factual(owner,q);stats['source_fact_reads']+=1
            fs.append(facts[p])
        modeled=sum(len(f.evidence.wire())+len(encode(f.paired.rows))+256 for f in facts.values())+len(qs)*64*320+65536
        require(modeled<=self.work_cap,'bounded read proof working set');stats['peak_work']=modeled
        geos=[dict(status='pending_memory'if g.pending else'unavailable',address=None,levels=(),relations=(),proof=None)for _ in qs]
        if gen is not None:
            try:
                stats['audit']=self._refresh_current(x);inv=validate_issue(x);cert=self._certificate if self.selective else None
                if cert is not None:require(cert.matches(x),'stale content seal')
                groups=defaultdict(list)
                for i,q in enumerate(qs):
                    if q.uncertain or len(q.orientations)!=1:continue
                    k=address(q);pid=x.memory._index.get(k)
                    if pid is None:geos[i]['status']='missing'
                    else:groups[pid].append((i,k))
                for pid,uses in sorted(groups.items()):
                    p=x.pages[pid];decoded=certified_decode(x,p,inv,self.cache,cert);stats['decoded_pages']+=1;slots={s.key:s for s in p.slots}
                    for i,k in uses:
                        f=fs[i];v=decoded[k];s=slots[k]
                        ok=f.evidence.status=='observed'and f.paired.rows and Slot.from_facts(k,f)==s and descriptor(s)==inv[k] and (match(v,f.paired,x.memory.policy)if type(x)is Issued else _same_field(v,f.paired))
                        geos[i]['status']='recovered'if ok else'interference'
                        if ok:geos[i].update(address=k,levels=tuple((j,l)for j,l,_ in v.rows),relations=tuple((j,p)for j,_,p in v.rows),proof=s.proof)
            except (ValueError,TypeError,AttributeError):
                geos=[dict(status='interference',address=None,levels=(),relations=(),proof=None)for _ in qs]
        require(self._state()==(epoch,gen,pin),'source changed during read')
        out=[]
        for packet,f,geo in zip(packets,fs,geos,strict=True):
            fact=asdict(f.evidence)|{'micro_mask':hex(f.micro_mask),'level_mask':hex(f.level_mask),'conflict_mask':hex(f.conflict_mask),'insufficient_mask':hex(f.insufficient_mask),'known_levels':f.levels}
            out.append(ReadFrame(owner._owner.namespace,epoch,gen,pin,sha256(packet).hexdigest(),fact,geo,dict(status=f.evidence.status,unknown_mask=hex(f.unknown_mask),confidence=None)))
        stats['ms']=(perf_counter()-t)*1e3
        return tuple(out),stats
    def read(self,packet):return self.read_packets((packet,))[0][0]
    def verify_read(self,prior,packet):
        if type(prior)is not ReadFrame:return False
        try:return prior==self.read(packet)
        except (ValueError,TypeError,AttributeError):return False
    def verify_proposal(self,prior,routes,**kwargs):
        if type(prior)is not ProposalFrame or prior.status in ('interference','pending_memory','budget','stale_or_pending'):return False
        try:return prior==self.propose(routes,**kwargs)
        except (ValueError,TypeError,AttributeError):return False
    def accounting(self):return dict(certificate_bytes=self._certificate.bytes()if self._certificate is not None else 0,certificate_budget=self.certificate_cap,work_cap=self.work_cap)
