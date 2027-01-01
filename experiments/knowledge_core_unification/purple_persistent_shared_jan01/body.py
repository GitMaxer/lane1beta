"""Concrete shared persistent source facade, one actual source write."""
from hashlib import sha256
from dataclasses import asdict
from ..hkb.body import KnowledgeBody
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.issuance import Pending
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_concrete_shared_body_jan01.body import op_proofs
from ..purple_shared_basis_jan01.codec import Policy,Memory,pages_for
from ..purple_shared_basis_jan01.gate import verify
from ..purple_integer_residual_jan01.fast_capture import pages_for as fast_pages_for
from .gate import PersistentSharedGate,combined_cost
from .interface import Adapter
from .observer import Closure,SharedTape
from ..purple_hkb_deep_law_jan01.histories import SCHEMA
from .certificate import validate_issue
from collections import defaultdict
from time import perf_counter

def valid_gate(g):
    try:return type(g)is PersistentSharedGate and type(g.owner._atlas)is PersistentAtlas and type(g.policy)is Policy and g.policy.lattice_bits==40 and g.guard.current()
    except(ValueError,TypeError,AttributeError):return False
def repack_candidate(g,d,work_cap):
    t=perf_counter();candidate,stats=g.build_candidate(d);verify(candidate,d.root,d.count,g.cache,g.issued,g._page_pins)
    bins=defaultdict(list)
    for p in candidate.pages:
        keys={s.key[:5]+(s.key[6],)for s in p.slots};require(len(keys)==1,'foreign page domain');bins[next(iter(keys))].append(p)
    old=g.issued.memory.allocation()['total'];cb=candidate.allocation()['total'];rows=max((sum(s.mask.bit_count()for p in ps for s in p.slots)for ps in bins.values()),default=0);require(old+2*cb+rows*512+65536<=work_cap,'repack work budget')
    pages=[];fn=fast_pages_for if g.policy.carrier=='geo'else pages_for
    for _,ps in sorted(bins.items()):
        fields={};slots=[]
        for p in ps:
            f=p.decode(g.policy,candidate.templates,g.cache);require(f is not None,'candidate numeric decode failure');fields.update(f);slots.extend(p.slots)
        pages.extend(fn(tuple(slots),fields,g.policy,candidate.templates,g.cache))
    m=Memory.assemble(g.owner,g.policy,g.owner._atlas.epoch,candidate.templates,tuple(pages));modeled=old+cb+m.allocation()['total']+rows*512+65536;require(modeled<=work_cap,'repack work budget')
    return m,dict(stats,explicit_repack=True,repack_work=modeled,repack_ms=(perf_counter()-t)*1e3,local_m_wire=cb,repacked_m_wire=m.allocation()['total'])
class Body:
    def __init__(self,g,*,cert_cap=64<<10,work_cap=4<<20,repack_work_cap=8<<20,tape=False,pending_proofs=()):
        require(valid_gate(g)and type(cert_cap)is int and 0<cert_cap<=1<<20 and g.cache.budget+cert_cap<=2<<20 and type(work_cap)is int and 0<work_cap<=32<<20 and type(repack_work_cap)is int and 0<repack_work_cap<=64<<20 and type(tape)is bool,'trusted persistent body')
        self.gate=g;self.owner=g.owner;self.adapter=Adapter(g,selective=True,certificate_cap=cert_cap,work_cap=work_cap);self.repack_work_cap=repack_work_cap;self._pending_operations=tuple(pending_proofs);self._journal_pin=None
        self.closure=Closure(g);compatible=all(g.owner.roles.get(p)==r for p,r in SCHEMA.items());self.tape=SharedTape(g)if tape and compatible else None;self.last_audit={};self.last_closure={};self.last_tape=dict(status='incompatible_schema',tape_current=False,law_ready=False,source_authority=False,execution_permitted=False)if tape and not compatible else None;self.last_recovery={}
        if g.issued.current():validate_issue(g.issued)
    @classmethod
    def open(cls,owner,policy,cap,*,cache_budget=448<<10,pair_budget=96<<10,tape=False,share_metadata=False):
        require(type(owner)is KnowledgeBody and type(policy)is Policy and policy.lattice_bits==40,'trusted source factory')
        PersistentAtlas.attach(owner,share_metadata=share_metadata)
        return cls(PersistentSharedGate(owner,policy,cap,cache_budget,pair_budget),tape=tape)
    def state(self):
        g=self.gate;require(valid_gate(g),'untrusted source');x=g.issued;d=g.pending
        if x.current():return dict(owner=self.owner._owner.namespace,epoch=x.epoch,generation=x.generation,source_directory=x.source_seal,atlas_root=self.owner._atlas._state.seal.hex(),status='current')
        require(type(d)is Pending and d.epoch==self.owner._atlas.epoch,'invalid pending')
        return dict(owner=self.owner._owner.namespace,epoch=d.epoch,generation=None,source_directory=d.source_seal,atlas_root=self.owner._atlas._state.seal.hex(),status='pending')
    def journal_pin(self):
        require(valid_gate(self.gate),'untrusted source');ep=self.owner._atlas.epoch
        if self._journal_pin is None or self._journal_pin[0]!=ep:self._journal_pin=(ep,sha256(self.owner.dumps()).hexdigest())
        return self._journal_pin[1]
    def consume(self):
        prior=self.owner._atlas._state;n=len(self.owner._journal)
        self.last_closure=self.closure.consume()
        if self.tape is not None:self.last_tape=asdict(self.tape.sync())
        require(self.owner._atlas._state is prior and len(self.owner._journal)==n and self.gate.guard.current(),"derived observer wrote source")
    def write(self,ops):
        g=self.gate;require(valid_gate(g)and g.issued.current(),'source pending or invalid');proofs=op_proofs(self.owner,ops);d=g.commit(g.prepare(g.issued,ops));self._pending_operations=proofs
        # Derived closure/tape cannot undo actual source commit; no replay.
        self.consume()
        return self.resume()
    def resume(self,*,repack=False):
        g=self.gate;d=g.pending;require(valid_gate(g)and type(d)is Pending and type(repack)is bool,'no valid pending source')
        self.last_recovery={}
        try:
            c=repack_candidate(g,d,self.repack_work_cap)if repack else g.build_candidate(d);self.last_recovery=dict(c[1]);x=g.issue(c,d)
        except (ValueError,TypeError,OverflowError)as exc:
            self.last_recovery=self.last_recovery|dict(refusal=str(exc));return SourceChange(d.epoch,None,d.source_seal,'source_committed_memory_pending',d.affected,self._pending_operations,str(exc))
        try:self.last_audit=self.adapter.refresh();reason=None
        except (ValueError,TypeError,AttributeError)as exc:self.last_audit=dict(refused=str(exc));reason='query certificate pending: '+str(exc)
        result=SourceChange(x.epoch,x.generation,x.source_seal,'source_and_memory_current',d.affected,self._pending_operations,reason);self._pending_operations=()
        if self.tape is not None:
            now=asdict(self.tape.status());self.last_tape=(self.last_tape or {})|{k:now[k]for k in ('status','source_epoch','memory_generation','tape_current','law_ready','reason')}
        return result
    def read(self,packet):return self.adapter.read(packet)
    def read_packets(self,packets):return self.adapter.read_packets(packets)
    def propose(self,routes,**kwargs):return self.adapter.propose(routes,**kwargs)
    def propose_batch(self,requests):return self.adapter.propose_batch(requests)
    def verify_read(self,prior,packet):return self.adapter.verify_read(prior,packet)
    def verify_proposal(self,prior,routes,**kwargs):return self.adapter.verify_proposal(prior,routes,**kwargs)
    def allocation(self):return self.gate.allocation()|dict(certificate=self.adapter.accounting(),closure=self.last_closure,tape=self.last_tape)
