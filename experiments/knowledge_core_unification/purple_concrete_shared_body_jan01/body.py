"""Explicit trusted detached concrete shared-lattice body.
No runtime integration, no altered shared TYPES, no alternate authority.
"""
from hashlib import sha256
from time import perf_counter
from collections import defaultdict
from ..hkb.contract import Observation,encode,require
from ..hkb.body import KnowledgeBody
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke,Pending
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_shared_basis_jan01.codec import Policy,Memory,pages_for
from ..purple_shared_basis_jan01.gate import SharedGate,verify,cost
from ..purple_integer_residual_jan01.fast_gate import FastIntegerGate
from ..purple_integer_residual_jan01.fast_capture import pages_for as fast_pages_for
from ..purple_integer_issued_query_jan01.interface import Adapter
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_integer_issued_query_jan01.certificate import validate_issue

TYPES=(SharedGate,FastIntegerGate)
def valid_gate(g):
    try:return type(g)in TYPES and type(g.policy)is Policy and g.policy.lattice_bits==40 and (g.policy.carrier=='flat'if type(g)is SharedGate else g.policy.carrier=='geo') and g.guard.current()
    except (ValueError,TypeError,AttributeError):return False
def op_proofs(owner,ops):
    require(type(ops)is tuple and 1<=len(ops)<=64 and all(type(o)in (Write,Revoke)for o in ops),'bounded source operations')
    out=[]
    for op in ops:
        if type(op)is Write:
            row=Observation.parse(op.packet,owner.parameters);out.append(('write',row.source,row.revision,row.group,sha256(op.packet).hexdigest(),op.expected_prior))
        else:out.append(('revoke',op.receipt))
    return tuple(out)
def repack_candidate(g,pending,work_cap):
    """Explicit second attempt only. Source-complete pending M candidate
    verified first; re-encode numeric fields of one domain at a time.
    No source-value substitution for recoding or hidden cap expansion.
    """
    t=perf_counter();candidate,stats=g.build_candidate(pending);verify(candidate,pending.root,pending.count,g.cache,g.issued,g._page_pins)
    # Candidate plus old retired M and prospective new serialized M, plus
    # at most one domain decoded working field map. Conservative model.
    bins=defaultdict(list)
    for p in candidate.pages:
        keys={s.key[:5]+(s.key[6],)for s in p.slots};require(len(keys)==1,'foreign page domain');bins[next(iter(keys))].append(p)
    old_bytes=g.issued.memory.allocation()['total'];candidate_bytes=candidate.allocation()['total']
    max_rows=max((sum(s.mask.bit_count()for p in ps for s in p.slots)for ps in bins.values()),default=0)
    modeled=old_bytes+2*candidate_bytes+max_rows*512+65536
    require(modeled<=work_cap,'repack work budget')
    pages=[];fn=fast_pages_for if type(g)is FastIntegerGate else pages_for
    for _,ps in sorted(bins.items()):
        fields={};slots=[]
        for p in ps:
            f=p.decode(g.policy,candidate.templates,g.cache);require(f is not None,'candidate numeric decode failure');fields.update(f);slots.extend(p.slots)
        pages.extend(fn(tuple(slots),fields,g.policy,candidate.templates,g.cache))
    m=Memory.assemble(g.owner,g.policy,g.owner._atlas.epoch,candidate.templates,tuple(pages))
    modeled=old_bytes+candidate_bytes+m.allocation()['total']+max_rows*512+65536;require(modeled<=work_cap,'repack work budget')
    stats=dict(stats,explicit_repack=True,repack_work=modeled,repack_ms=(perf_counter()-t)*1e3,local_m_wire=candidate_bytes,repacked_m_wire=m.allocation()['total'])
    return m,stats

class ConcreteBody:
    """Trusted factory. Caller explicitly selects integer or flat codec."""
    def __init__(self,gate,*,cert_cap=64<<10,work_cap=4<<20,repack_work_cap=8<<20,pending_proofs=()):
        require(valid_gate(gate)and type(cert_cap)is int and 0<cert_cap<=1<<20 and gate.cache.budget+cert_cap<=2<<20 and type(work_cap)is int and 0<work_cap<=32<<20 and type(repack_work_cap)is int and 0<repack_work_cap<=64<<20,'trusted concrete gate')
        require(gate.issued.current()or type(gate.pending)is Pending,'source issuance not current or pending')
        self.gate=gate;self.owner=gate.owner;self.adapter=Adapter(gate,selective=True,certificate_cap=cert_cap,work_cap=work_cap)
        self.repack_work_cap=repack_work_cap;self._pending_operations=tuple(pending_proofs);self.last_audit={}
        self.last_recovery={};self._journal_pin=None
        if gate.issued.current():
            validate_issue(gate.issued)
    @classmethod
    def open(cls,owner,policy,combined_budget,*,cache_budget=448<<10,pair_budget=96<<10,cert_cap=64<<10,work_cap=4<<20,repack_work_cap=8<<20):
        require(type(owner)is KnowledgeBody and type(policy)is Policy and policy.lattice_bits==40 and type(combined_budget)is int and 0<combined_budget<=2**31,'explicit concrete source/codec cap')
        if policy.carrier=='geo':
            g=FastIntegerGate(owner,policy,combined_budget,cache_budget,pair_budget)
        else:g=SharedGate(owner,policy,combined_budget,0)
        return cls(g,cert_cap=cert_cap,work_cap=work_cap,repack_work_cap=repack_work_cap)
    def state(self):
        require(valid_gate(self.gate),'untrusted owner mutation')
        x=self.gate.issued;d=self.gate.pending
        if x.current():return dict(owner=self.owner._owner.namespace,epoch=x.epoch,generation=x.generation,source_directory=x.source_seal,status='current')
        require(type(d)is Pending and d.epoch==self.owner._atlas.epoch and d.prior is x,'invalid pending')
        return dict(owner=self.owner._owner.namespace,epoch=d.epoch,generation=None,source_directory=d.source_seal,status='pending')
    def journal_pin(self):
        require(valid_gate(self.gate),'untrusted owner mutation')
        epoch=self.owner._atlas.epoch
        if self._journal_pin is None or self._journal_pin[0]!=epoch:
            self._journal_pin=(epoch,sha256(self.owner.dumps()).hexdigest())
        return self._journal_pin[1]
    def write(self,operations):
        g=self.gate;require(valid_gate(g)and g.issued.current(),'source pending or invalid')
        proofs=op_proofs(self.owner,operations);p=g.prepare(g.issued,operations);d=g.commit(p);self._pending_operations=proofs
        return self.resume()
    def resume(self,*,repack=False):
        g=self.gate;d=g.pending;require(valid_gate(g)and type(d)is Pending and type(repack)is bool,'no valid pending source')
        self.last_recovery={}
        try:
            c=repack_candidate(g,d,self.repack_work_cap)if repack else g.build_candidate(d)
            self.last_recovery=dict(c[1]);x=g.issue(c,d)
        except (ValueError,TypeError,OverflowError)as exc:
            self.last_recovery=self.last_recovery|dict(refusal=str(exc))
            return SourceChange(d.epoch,None,d.source_seal,'source_committed_memory_pending',d.affected,self._pending_operations,str(exc))
        # Source and numeric M are current regardless of query certificate
        # readiness. Certificate failure never grants stale proposal.
        try:self.last_audit=self.adapter.refresh();reason=None
        except (ValueError,TypeError,AttributeError)as exc:self.last_audit=dict(refused=str(exc));reason='query certificate pending: '+str(exc)
        result=SourceChange(x.epoch,x.generation,x.source_seal,'source_and_memory_current',d.affected,self._pending_operations,reason)
        self._pending_operations=()
        return result
    def read(self,packet):return self.adapter.read(packet)
    def read_packets(self,packets):return self.adapter.read_packets(packets)
    def propose(self,routes,**kwargs):return self.adapter.propose(routes,**kwargs)
    def propose_batch(self,requests):return self.adapter.propose_batch(requests)
    def verify_read(self,prior,packet):return self.adapter.verify_read(prior,packet)
    def verify_proposal(self,prior,routes,**kwargs):return self.adapter.verify_proposal(prior,routes,**kwargs)
    def allocation(self):return self.gate.allocation()|dict(certificate=self.adapter.accounting(),repack_work_cap=self.repack_work_cap)
