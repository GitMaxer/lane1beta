"""N62 matched actual fresh source, exact wire, stock metadata and CPU."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import json
from pytest import MonkeyPatch
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.test_multi_orientation_progressive_context import setup as family_setup
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import issue_compact_contextual_progressive_advisory,unpack_contextual_progressive_advisory
from ..goa_orange_integration.structured_contextual_progressive_advisory import issue_structured_compact_contextual_progressive_advisory
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from ..goa_orange_native.test_role_bridge import fixture as native_fixture
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import run
from .test_compact_contextual_progressive_observer import parity
from . import typed_observer_dispatch as u
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

_PATHS=('full','reissue_compact','expand_compare','structured_reissue','structured_expand_compare')
def issue(body,args,path):
    if path=='full':
        v=issue_contextual_progressive_advisory(body,**args)
        r=u.ContextualProgressiveObserverRequest(**args,wire=v.wire)
    else:
        f=issue_structured_compact_contextual_progressive_advisory if path.startswith('structured')else issue_compact_contextual_progressive_advisory
        v=f(body,**args);r=u.CompactContextualProgressiveObserverRequest(**args,wire=v.wire,verification_mode=path)
    return v,r

def bench():
    rows=[];compression=[]
    for family in (False,True):
        body,c=family_setup()if family else setup();raw=body.dumps()
        scenarios=(('multi_orientation',c),)if family else(('single',c[:1]),('multi',c))
        with MonkeyPatch.context()as mp:
            reads,frames,fw=instrument(mp)
            with actual(62031+int(family))as(q,a,h,other,weight_sha):
                stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
                for source in (h,other):
                    with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                        for engine,contexts in scenarios:
                            args=dict(contexts=contexts,engine=engine);stats={p:[]for p in _PATHS}
                            for repeat in range(3):
                                vals={}
                                for path in (_PATHS if repeat%2==0 else tuple(reversed(_PATHS))):
                                    reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                    v,r=issue(body,args,path)
                                    wall_send=(perf_counter()-start)*1000;cpu_send=(process_time()-cpu)*1000
                                    cs=len(reads);bs=sum(len(pk)+len(fw(f))for _,pk,f in reads);fs=len(frames)
                                    start=perf_counter();commit=u.commit_typed_observer_request(r);commit_ms=(perf_counter()-start)*1000
                                    reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                    x=run(body,r,a,commit);wall_recv=(perf_counter()-start)*1000;cpu_recv=(process_time()-cpu)*1000
                                    cr=len(reads);br=sum(len(pk)+len(fw(f))for _,pk,f in reads);fr=len(frames)
                                    assert x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint and x.physical_ticks_added==0
                                    assert cs==fs==cr==fr==x.external_source_calls and bs==br==x.external_source_bytes
                                    vals[path]=(v,x);stats[path].append(dict(send_ms=wall_send,send_cpu_ms=cpu_send,receive_ms=wall_recv,receive_cpu_ms=cpu_recv,
                                        commit_ms=commit_ms,total_ms=wall_send+wall_recv+commit_ms,total_cpu_ms=cpu_send+cpu_recv,
                                        calls=cs+cr,bytes=bs+br,serializations=fs+fr,wire_bytes=len(v.wire),
                                        paid_shared_table_bytes=0 if path=='full'else v.shared_table_bytes))
                                full,x=vals['full'];compact=vals['reissue_compact'][0]
                                for path in _PATHS[1:]:
                                    v,y=vals[path];assert v==compact and unpack_contextual_progressive_advisory(v.wire)==full.wire
                                    parity(x,y)
                                assert not port._SESSION.get().events and not port._SESSION.get().windows
                            rows.append(dict(engine=engine,native_c=source.fingerprint,plans=sum(len(z.requests)for z in contexts),
                                methods={k:{f:median(z[f]for z in v)for f in v[0]}for k,v in stats.items()}))
                            if source is h:
                                # Generic compression control on already-produced
                                # bytes only; not an accepted observer route.
                                import gzip
                                row=dict(engine=engine,full_bytes=len(full.wire),compact_bytes=len(compact.wire),methods={})
                                for label,wire in (('full',full.wire),('compact',compact.wire)):
                                    values=[]
                                    for _ in range(5):
                                        start=process_time();gz=gzip.compress(wire,compresslevel=6,mtime=0);cm=(process_time()-start)*1000
                                        start=process_time();back=gzip.decompress(gz);dm=(process_time()-start)*1000;assert back==wire
                                        values.append(dict(bytes=len(gz),compress_cpu_ms=cm,decompress_cpu_ms=dm))
                                    row['methods'][label]={k:median(m[k]for m in values)for k in values[0]}
                                compression.append(row)
                    assert published==[]
                assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and body.dumps()==raw
    return dict(panels=rows,repeats=3,component='readout_neutral_only',physical_ticks_added=0,semantic_claim=False,
        all_shared_bytes_paid=True,gzip_pure_control=compression)

def peak():
    """Actual source acquisition + sender/receiver Python traced peaks, not RSS."""
    import tracemalloc
    body,c=setup();a,refs=native_fixture();lease=a.view.compose(*refs);args=dict(contexts=c,engine='multi')
    results=[]
    with a.open(lease,mode='observe',record_dendrites=False):
        for path in _PATHS:
            samples=[]
            for _ in range(2):
                tracemalloc.start();v,r=issue(body,args,path);sp=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
                commit=u.commit_typed_observer_request(r)
                tracemalloc.start();x=run(body,r,a,commit);rp=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
                assert x.canonical_reissue_matched and x.external_source_calls==154 and x.physical_ticks_added==0
                samples.append(dict(sender_peak_bytes=sp,receiver_peak_bytes=rp,source_calls=x.external_source_calls,wire_bytes=len(v.wire)))
                del x,r,v,commit
            results.append(dict(path=path,**{k:median(z[k]for z in samples)for k in samples[0]}))
    return dict(measurement='Python tracemalloc peak during actual source/current sender and receiver separately; not RSS/whole native memory',repeats=2,rows=results)

if __name__=='__main__':
    import sys
    is_peak='--peak'in sys.argv;data=peak()if is_peak else bench()
    p=Path(__file__).with_name('N62_PYTHON_PEAK.json'if is_peak else'N62_RESULTS.json')
    p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n');print(p,sha256(p.read_bytes()).hexdigest())
