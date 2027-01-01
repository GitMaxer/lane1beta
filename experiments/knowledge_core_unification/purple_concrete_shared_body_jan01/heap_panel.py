"""Fresh process actual sole-M body/checkpoint export/restore resource probe."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from ..purple_compact_sole_jan01.heap_probe import proc,retained
from ..purple_integer_issued_query_jan01.world import make,panel,read_panel
from ..purple_shared_basis_jan01.codec import Policy
from .body import ConcreteBody
from .checkpoint import export,restore,h
from .receiver import Blue,Yellow,Receiver,state_pin
def run(mode):
    gc.collect();tracemalloc.start();base=proc();seed=24441;b,f,p,r=make(seed,48,'correlated',24);t=perf_counter();body=ConcreteBody.open(b,Policy(('sense',),seed,'geo'if mode=='integer'else'flat',True,lattice_bits=40),1<<20);build=(perf_counter()-t)*1e3
    y=Yellow(body.owner._owner.namespace);bl=Blue(body.owner._owner.namespace);qs=panel(f,p,seed+81,1)[0][:4];pkts=read_panel(f,p,seed+82,8);pr=body.propose_batch(qs).frames;rd=body.read_packets(pkts)[0]
    for q,x in zip(qs,pr,strict=True):assert y.receive(body,x.wire(),q,expected_state=state_pin(body)).verified
    for p0,x in zip(pkts,rd,strict=True):assert bl.receive(body,x.wire(),p0,expected_state=state_pin(body)).verified
    def snap(a):
        gc.collect();v=proc();return v|dict(heap=retained(a,y,bl),allocation=a.allocation())
    live=snap(body);tracemalloc.reset_peak();t=perf_counter();raw=export(body);save_ms=(perf_counter()-t)*1e3;artifact=len(raw);after_export=proc()
    t=perf_counter();restored=restore(raw,h(raw));load_ms=(perf_counter()-t)*1e3;transient=proc();assert restored.state()==body.state()
    del body,b,raw;gc.collect();restored_only=snap(restored)
    yw=y.checkpoint();bw=bl.checkpoint();y=Receiver.restore(yw,h(yw),minimum_epoch=restored.state()['epoch']);bl=Receiver.restore(bw,h(bw),minimum_epoch=restored.state()['epoch'])
    t=perf_counter();pr2=restored.propose_batch(qs).frames;rd2=restored.read_packets(pkts)[0]
    assert tuple(x.wire()for x in pr)==tuple(x.wire()for x in pr2)and tuple(x.wire()for x in rd)==tuple(x.wire()for x in rd2)
    assert all(y.receive(restored,x.wire(),q,expected_state=state_pin(restored)).replay for q,x in zip(qs,pr2,strict=True))
    assert all(bl.receive(restored,x.wire(),p0,expected_state=state_pin(restored)).replay for p0,x in zip(pkts,rd2,strict=True))
    final=snap(restored);replay_ms=(perf_counter()-t)*1e3;tracemalloc.stop()
    return dict(mode=mode,seed=seed,build_ms=build,base=base,live=live,after_export=after_export,transient=transient,restored_only=restored_only,final=final,artifact_bytes=artifact,receiver_bytes=(len(yw),len(bw)),save_trace_ms=save_ms,load_trace_ms=load_ms,replay_trace_ms=replay_ms)
if __name__=='__main__':
    mode=sys.argv[1];x=run(mode);Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x['live']['heap']['model_bytes'],x['restored_only']['heap']['model_bytes'],x['final']['heap']['model_bytes'],x['artifact_bytes'],x['transient']['trace_peak'],x['final']['rss_kib'],flush=True)
