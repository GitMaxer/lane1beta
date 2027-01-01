"""Actual trusted concrete source adapters, independent Blue/Yellow replay and checkpoint."""
from pathlib import Path
from time import perf_counter
from dataclasses import asdict
import json,sys,resource
import numpy as np
from ..hkb.bound_world import read_packet
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_shared_basis_jan01.gate import match
from ..purple_integer_issued_query_jan01.world import make,operations,panel,read_panel
from ..purple_integer_issued_query_jan01.benchmark import compare
from ..purple_integer_issued_query_jan01.query import Request
from ..purple_compact_sole_jan01.heap_probe import retained
from .body import ConcreteBody
from .checkpoint import export,restore,h
from .receiver import Blue,Yellow,Receiver,state_pin
MODES=('flat','integer')
DEV=((24301,24,'correlated',12),)
HELD=((24311,48,'repeated',24),(24313,48,'correlated',24),(24317,48,'unstructured',24),(24319,96,'correlated',48))
P=Path(__file__).parent
def run(seed,n,regime,cs):
    arms={};initial={}
    for mode in MODES:
        b,f,p,r=make(seed,n,regime,cs);t=perf_counter();body=ConcreteBody.open(b,Policy(('sense',),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<20);build=(perf_counter()-t)*1e3
        arms[mode]=dict(body=body,f=f,p=p,r=r,blue=Blue(b._owner.namespace),yellow=Yellow(b._owner.namespace))
        initial[mode]=dict(build_ms=build,allocation=body.allocation())
    ref=arms['flat'];ops=[('initial',None)]+operations(ref['f'],ref['p'],ref['r'])
    phases=[];previous={};rng=np.random.default_rng(seed+99)
    for idx,(name,op)in enumerate(ops):
        row={};changes={}
        for m in rng.permutation(MODES):
            a=arms[m];g=a['body'];prior=previous.get(m)
            if op:
                old=g.state();t=perf_counter();res=g.write(op);ms=(perf_counter()-t)*1e3;assert res.status=='source_and_memory_current';changes[m]=asdict(res)|dict(ms=ms,old=old,certificate=g.last_audit)
                assert g.state()['epoch']>old['epoch']
                # Previous verified frames rejected at current state even
                # when weak-witness update leaves M/root unchanged.
                y=a['yellow'].receive(g,prior['proposal_wire'],prior['request'],expected_state=state_pin(g));b=a['blue'].receive(g,prior['read_wire'],prior['packet'],expected_state=state_pin(g))
                assert not y.verified and not b.verified
            requests=panel(a['f'],a['p'],seed+idx*121,1)[0][:4];packets=read_panel(a['f'],a['p'],seed+idx*121,8)
            # Actual public producer timings.
            t=perf_counter();props=g.propose_batch(requests).frames;reads=g.read_packets(packets)[0];produce=(perf_counter()-t)*1e3
            # Independent full-proof receivers and replay; exact bound wire.
            receipts=[];t=perf_counter()
            for q,pr in zip(requests,props,strict=True):
                x=a['yellow'].receive(g,pr.wire(),q,expected_state=state_pin(g));z=a['yellow'].receive(g,pr.wire(),q,expected_state=state_pin(g))
                assert x.verified and z.verified and z.replay and x.receipt_sha==z.receipt_sha and not x.execution_permitted and not x.source_authority
                receipts.append(asdict(x))
            for p,fr in zip(packets,reads,strict=True):
                x=a['blue'].receive(g,fr.wire(),p,expected_state=state_pin(g));z=a['blue'].receive(g,fr.wire(),p,expected_state=state_pin(g))
                assert x.verified and z.verified and z.replay and x.receipt_sha==z.receipt_sha and not x.execution_permitted and not x.source_authority
                receipts.append(asdict(x))
            receive=(perf_counter()-t)*1e3
            # Exact checkpoint restore to a fresh concrete source owner;
            # independent source verification and exact M bytes, no cached
            # decoded fields or prior process page identities serialized.
            t=perf_counter();raw=export(g);save=(perf_counter()-t)*1e3;t=perf_counter();z=restore(raw,h(raw));load=(perf_counter()-t)*1e3
            assert z.state()==g.state()and z.owner.dumps()==g.owner.dumps()and z.gate.issued.memory.wire()==g.gate.issued.memory.wire()and export(z)==raw
            t=perf_counter();pr2=z.propose_batch(requests).frames;rd2=z.read_packets(packets)[0];replay_ms=(perf_counter()-t)*1e3
            assert tuple(x.wire()for x in props)==tuple(x.wire()for x in pr2)and tuple(x.wire()for x in reads)==tuple(x.wire()for x in rd2)
            # Same exact checkpoint is idempotent and can replay; older
            # checkpoint after epoch advances is blocked by receiver floor.
            assert a['yellow'].receive(z,props[0].wire(),requests[0],expected_state=state_pin(z)).replay
            assert a['blue'].receive(z,reads[0].wire(),packets[0],expected_state=state_pin(z)).replay
            if prior:
                stale=restore(prior['checkpoint'],h(prior['checkpoint']))
                assert a['yellow'].receive(stale,prior['proposal_wire'],prior['request'],expected_state=state_pin(stale)).status=='source_rollback_or_fork'
                assert a['blue'].receive(stale,prior['read_wire'],prior['packet'],expected_state=state_pin(stale)).status=='source_rollback_or_fork'
                del stale
            # Independently inspect every source-qualified address, including
            # partial conflict/weak/revoked fact states.
            ks=tuple(key(w,a['p'][w])for w in a['f'])+(key('spare',a['p'][list(a['f'])[3]]),)
            exact=negative=0
            for k,(s,v)in zip(ks,z.gate.issued.read_batch(ks),strict=True):
                fact=factual(z.owner,_probe(k)).paired
                if fact.rows:assert s=='recovered'and match(v,fact,z.gate.policy);exact+=1
                else:assert v is None;negative+=1
            previous[m]=dict(checkpoint=raw,proposal_wire=props[0].wire(),request=requests[0],read_wire=reads[0].wire(),packet=packets[0])
            # Continue from restored source owner; release original concrete
            # instance. Receiver stores bounded hashes only.
            a['body']=z
            receiver_bytes={}
            for channel in ('blue','yellow'):
                old_receiver=a[channel];wire=old_receiver.checkpoint();new_receiver=Receiver.restore(wire,h(wire),minimum_epoch=z.state()['epoch'])
                assert new_receiver.checkpoint()==wire;receiver_bytes[channel]=len(wire);a[channel]=new_receiver
            assert a['yellow'].receive(z,props[0].wire(),requests[0],expected_state=state_pin(z)).replay
            assert a['blue'].receive(z,reads[0].wire(),packets[0],expected_state=state_pin(z)).replay
            row[m]=dict(state=z.state(),journal_pin=z.journal_pin(),checkpoint_sha=h(raw),checkpoint_bytes=len(raw),m_wire_bytes=len(z.gate.issued.memory.wire()),save_ms=save,load_ms=load,replay_ms=replay_ms,produce_ms=produce,receive_and_replay_ms=receive,receipts=receipts,exact=exact,negative=negative,allocation=z.allocation(),heap=retained(z,a['blue'],a['yellow']),receivers=dict(blue=a['blue'].allocation(),yellow=a['yellow'].allocation()),receiver_checkpoint_bytes=receiver_bytes)
            # Keep current frames only for cross-carrier parity below.
            row[m]['props']=props;row[m]['reads']=reads
        assert arms['flat']['body'].owner.dumps()==arms['integer']['body'].owner.dumps()
        assert row['flat']['state']['epoch']==row['integer']['state']['epoch'] and row['flat']['state']['source_directory']==row['integer']['state']['source_directory'] and row['flat']['journal_pin']==row['integer']['journal_pin']
        if changes:
            assert all(changes['flat'][k]==changes['integer'][k]for k in ('source_epoch','source_directory','status','changed_addresses','operations'))
        worst=ties=0
        for a,b in zip(row['flat']['props'],row['integer']['props'],strict=True):
            if a.status=='budget'or b.status=='budget':continue
            e,t=compare(a,b,False);worst=max(worst,e);ties+=t
        for a,b in zip(row['flat']['reads'],row['integer']['reads'],strict=True):assert a.factual==b.factual and a.geometry==b.geometry and a.uncertainty==b.uncertainty
        for m in MODES:row[m].pop('props');row[m].pop('reads')
        phases.append(dict(phase=name,changes=changes,rows=row,max_distance_error=worst,ties=ties))
        print(seed,name,[(m,row[m]['checkpoint_bytes'],round(row[m]['load_ms'],1),round(row[m]['receive_and_replay_ms'],1),row[m]['exact'],row[m]['negative'])for m in MODES],flush=True)
    return dict(seed=seed,n=n,regime=regime,context_size=cs,cap=1<<20,initial=initial,phases=phases,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='dev':x=run(*DEV[0]);f='dev.json'
    else:x=run(*HELD[int(arg)]);f='held_'+str(x['seed'])+'.json'
    (P/f).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
