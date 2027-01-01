"""Actual pending checkpoint/reissue under immutable fixed cap.
Feasible cap constructed from independent dry-run of same declared fixture.
"""
from pathlib import Path
import json,sys
from time import perf_counter
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy
from .gate import combined_cost
from .checkpoint import transition_wire
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.bound_world import read_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_integer_issued_query_jan01.query import Request
from .body import Body,repack_candidate
from .checkpoint import export,restore,h
from .receiver import Yellow,Blue,state_pin

def setup(mode,seed,cap=1<<20):
    b,f,p,r=make(seed,24,'correlated',12);a=Body.open(b,Policy(('sense',),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),cap,share_metadata=True)
    return a,f,p,r
def plan_cap(mode,seed):
    a,f,p,r=setup(mode,seed);ops=operations(f,p,r);revoke=next(o for n,o in ops if n=='revoke');reacquire=next(o for n,o in ops if n=='reacquire');assert a.write(revoke).status=='source_and_memory_current';before=a.gate.allocation()['combined']
    g=a.gate;d=g.commit(g.prepare(g.issued,reacquire));local,_=g.build_candidate(d);rebuilt,stats=repack_candidate(g,d,a.repack_work_cap);lc=combined_cost(local,g.incidence,d.root)['combined'];rc=combined_cost(rebuilt,g.incidence,d.root)['combined'];cap=max(before,rc)
    return dict(before=before,local=lc,repack=rc,cap=cap,feasible=cap<lc,stats=stats)
def feasible(mode,seed):
    plan=plan_cap(mode,seed)
    assert plan['feasible'],plan
    a,f,p,r=setup(mode,seed,plan['cap']);ops=operations(f,p,r);revoke=next(o for n,o in ops if n=='revoke');reacquire=next(o for n,o in ops if n=='reacquire')
    assert a.write(revoke).status=='source_and_memory_current'
    w=list(f)[-1];packet=read_packet(w,place=p[w]);q=Request((Route(p[w],'sense','agent','patient',f[w]),),top_k=1)
    y=Yellow(a.owner._owner.namespace);b=Blue(a.owner._owner.namespace);old=a.propose_batch((q,)).frames[0];oldr=a.read(packet);assert y.receive(a,old.wire(),q,expected_state=state_pin(a)).verified and b.receive(a,oldr.wire(),packet,expected_state=state_pin(a)).verified
    x=a.write(reacquire);assert x.status=='source_committed_memory_pending'and a.gate.pending is not None
    transition=transition_wire(a.gate.transition);raw=export(a);z=restore(raw,h(raw));assert z.state()==a.state()and not z.gate.issued.current()and export(z)==raw and transition_wire(z.gate.transition)==transition and z.closure.current()
    pending=z.propose_batch((q,)).frames[0];pr=z.read(packet);assert pending.status=='pending_memory'and pr.geometry['status']=='pending_memory'
    yr=y.receive(z,pending.wire(),q,expected_state=state_pin(z));br=b.receive(z,pr.wire(),packet,expected_state=state_pin(z));assert yr.verified and yr.candidate is None and br.verified and br.geometry_status=='pending_memory'
    assert not y.receive(z,old.wire(),q,expected_state=state_pin(z)).verified
    # Ordinary same-cap retry cannot publish fragmented layout.
    assert z.resume().status=='source_committed_memory_pending';source=z.owner.dumps();root=z.state()['source_directory'];epoch=z.state()['epoch']
    final=z.resume(repack=True);assert final.status=='source_and_memory_current'and z.gate.combined_budget==plan['cap']and z.owner.dumps()==source and z.state()['source_directory']==root and z.state()['epoch']==epoch
    frame=z.propose_batch((q,)).frames[0];read=z.read(packet);assert y.receive(z,frame.wire(),q,expected_state=state_pin(z)).verified and b.receive(z,read.wire(),packet,expected_state=state_pin(z)).verified and read.geometry['status']=='recovered'
    assert not y.receive(z,pending.wire(),q,expected_state=state_pin(z)).verified
    exact=0
    for w in f:
        fr=z.read(read_packet(w,place=p[w]));assert fr.geometry['status']=='recovered';exact+=1
    return dict(mode=mode,seed=seed,plan=plan,pending_checkpoint_bytes=len(raw),pending_source_epoch=epoch,final=final.__dict__,recovery=z.last_recovery,allocation=z.allocation(),exact=exact)
def impossible(mode,seed):
    a,f,p,r=setup(mode,seed);cap=a.gate.allocation()['combined'];# independent fresh same fixture, cap fixed before commit.
    b,f,p,r=setup(mode,seed,cap);w=list(f)[2];ops=[]
    for rev in range(1,17):
        for z in ('red','blue'):ops.append(Write(write_packet(w,z,f[w],p[w],rev),rev-1))
    result=b.write(tuple(ops));assert result.status=='source_committed_memory_pending';d=b.gate.pending;lower=combined_cost(b.gate.issued.memory,b.gate.incidence,d.root)['total'];assert lower>cap
    raw=export(b);z=restore(raw,h(raw));assert z.state()==b.state();x=z.resume(repack=True);assert x.status=='source_committed_memory_pending'and z.gate.pending is not None and z.gate.combined_budget==cap
    return dict(mode=mode,seed=seed,cap=cap,source_lower_bound=lower,checkpoint_bytes=len(raw),result=x.__dict__,state=z.state(),recovery=z.last_recovery)
if __name__=='__main__':
    mode=sys.argv[1];seed=int(sys.argv[2])if len(sys.argv)>2 else 24651
    plan=plan_cap(mode,seed);print('plan',mode,plan,flush=True)
    x=dict(feasible=feasible(mode,seed),impossible=impossible(mode,seed+7));Path(__file__).with_name('pending_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x['feasible']['allocation']['combined'],x['impossible']['source_lower_bound'],flush=True)
