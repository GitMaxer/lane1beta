"""Actual cross-page last-anchor lifecycle including exact checkpoint and receiver fence."""
import json,sys
from pathlib import Path
from dataclasses import asdict
from ..purple_shared_basis_jan01.adversarial import fixture
from ..purple_shared_basis_jan01.codec import Policy,key as tkey
from ..hkb.lattice import Field
from ..hkb.bound_world import read_packet
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_shared_basis_jan01.gate import match
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_integer_issued_query_jan01.query import Request
from .body import Body
from .checkpoint import export,restore,h
from .receiver import Blue,Yellow,Receiver,state_pin
def run(mode,seed=24681):
    b,f,p,r=fixture(seed);a=Body.open(b,Policy(('sense',),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<20,share_metadata=True);ids=list(f);rare=tkey((.75,.15,.10));assert rare in {tkey(q)for _,q in a.gate.issued.memory.templates}
    y=Yellow(a.owner._owner.namespace);bl=Blue(a.owner._owner.namespace);w=ids[2];pkt=read_packet(w,place=p[w]);q=Request((Route(p[w],'sense','agent','patient',f[w]),),top_k=1)
    rows=[];old_raw=export(a);old_read=a.read(pkt);old_proposal=a.propose_batch((q,)).frames[0]
    assert y.receive(a,old_proposal.wire(),q,expected_state=state_pin(a)).verified and bl.receive(a,old_read.wire(),pkt,expected_state=state_pin(a)).verified
    for i in (0,8,16):
        k=ids[i];v=Field(tuple((j,l,(.13,.37,.50))if j==0 else(j,l,x)for j,l,x in f[k].rows));s=a.write(tuple(Write(write_packet(k,z,v,p[k],1),0)for z in ('red','blue')));assert s.status=='source_and_memory_current'
        present=rare in {tkey(x)for _,x in a.gate.issued.memory.templates};assert present==(i!=16)
        raw=export(a);z=restore(raw,h(raw));assert z.gate.issued.memory.wire()==a.gate.issued.memory.wire()and z.state()==a.state()and z.gate.transition is None and z.closure.current()
        exact=0
        for w0 in f:
            k0=key(w0,p[w0]);status,v0=z.gate.issued.read_batch((k0,))[0];truth=factual(z.owner,_probe(k0)).paired;assert status=='recovered'and match(v0,truth,z.gate.policy);exact+=1
        pr=z.propose_batch((q,)).frames[0];rr=z.read(pkt);assert y.receive(z,pr.wire(),q,expected_state=state_pin(z)).verified and bl.receive(z,rr.wire(),pkt,expected_state=state_pin(z)).verified
        ywire=y.checkpoint();bwire=bl.checkpoint();y=Receiver.restore(ywire,h(ywire),minimum_epoch=z.state()['epoch']);bl=Receiver.restore(bwire,h(bwire),minimum_epoch=z.state()['epoch'])
        assert y.receive(z,pr.wire(),q,expected_state=state_pin(z)).replay and bl.receive(z,rr.wire(),pkt,expected_state=state_pin(z)).replay
        rows.append(dict(anchor=i,rare_present=present,state=z.state(),metrics=dict(a.gate.issued.metrics),certificate=a.last_audit,checkpoint_bytes=len(raw),m_wire_bytes=len(z.gate.issued.memory.wire()),exact=exact,receiver_bytes=(len(ywire),len(bwire))))
        a=z
    stale=restore(old_raw,h(old_raw));assert y.receive(stale,old_proposal.wire(),q,expected_state=state_pin(stale)).status=='source_rollback_or_fork' and bl.receive(stale,old_read.wire(),pkt,expected_state=state_pin(stale)).status=='source_rollback_or_fork'
    return dict(mode=mode,seed=seed,rows=rows)
if __name__=='__main__':
    mode=sys.argv[1];x=run(mode);Path(__file__).with_name('anchor_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x['rows'][-1],flush=True)
