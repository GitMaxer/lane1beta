"""N60 same actual HKB + receiver costs, standalone paid shared tables."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
import json
from pytest import MonkeyPatch
from ..goa_orange_integration.test_multi_calibrated_progressive_context import setup
from ..goa_orange_integration.contextual_progressive_advisory import issue_contextual_progressive_advisory
from ..goa_orange_integration.compact_contextual_progressive_advisory import (pack_contextual_progressive_advisory,
    unpack_contextual_progressive_advisory,issue_compact_contextual_progressive_advisory)
from ..goa_orange_integration_review.test_prepared_geometry_batch import instrument
from .test_contrastive_observer import actual
from .test_contextual_progressive_observer import run
from .test_compact_contextual_progressive_observer import parity
from . import typed_observer_dispatch as u
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[]
    for split in (False,True):
        body,ctx=setup(split=split);raw=body.dumps()
        with MonkeyPatch.context()as mp:
            reads,frames,fw=instrument(mp)
            with actual(60021+int(split))as(q,a,h,other,weight_sha):
                stock=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
                for source in (h,other):
                    with rr.role_session(q,a.bank,source=source,mode='observe',record_dendrites=False)as published:
                        for engine,contexts in (('single',ctx[:1]),('multi',ctx)):
                            paths=('full','compact','expand_compare');stats={p:[]for p in paths};codec=[]
                            args=dict(contexts=contexts,engine=engine)
                            for repeat in range(3):
                                vals={}
                                for path in (paths if repeat%2==0 else tuple(reversed(paths))):
                                    reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                    if path=='full':
                                        issued=issue_contextual_progressive_advisory(body,**args)
                                        request=u.ContextualProgressiveObserverRequest(**args,wire=issued.wire)
                                    else:
                                        issued=issue_compact_contextual_progressive_advisory(body,**args)
                                        request=u.CompactContextualProgressiveObserverRequest(**args,wire=issued.wire,verification_mode='expand_compare'if path=='expand_compare'else'reissue_compact')
                                    wall_send=(perf_counter()-start)*1000;cpu_send=(process_time()-cpu)*1000
                                    cs=len(reads);bs=sum(len(pk)+len(fw(f))for _,pk,f in reads);fs=len(frames)
                                    start=perf_counter();commit=u.commit_typed_observer_request(request);commit_ms=(perf_counter()-start)*1000
                                    reads.clear();frames.clear();start=perf_counter();cpu=process_time()
                                    x=run(body,request,a,commit);wall_recv=(perf_counter()-start)*1000;cpu_recv=(process_time()-cpu)*1000
                                    cr=len(reads);br=sum(len(pk)+len(fw(f))for _,pk,f in reads);fr=len(frames)
                                    assert x.canonical_reissue_matched and x.native.native_c_fingerprint==source.fingerprint and x.physical_ticks_added==0
                                    assert cs==fs==cr==fr==x.external_source_calls and bs==br==x.external_source_bytes
                                    vals[path]=(issued,x)
                                    stats[path].append(dict(send_ms=wall_send,send_cpu_ms=cpu_send,receive_ms=wall_recv,receive_cpu_ms=cpu_recv,
                                        commit_ms=commit_ms,total_ms=wall_send+wall_recv+commit_ms,total_cpu_ms=cpu_send+cpu_recv,
                                        calls=cs+cr,bytes=bs+br,serializations=fs+fr,wire_bytes=len(issued.wire),
                                        paid_shared_table_bytes=0 if path=='full'else issued.shared_table_bytes))
                                full,x=vals['full'];compact,y=vals['compact'];expanded,z=vals['expand_compare'];parity(x,y);parity(x,z);assert compact==expanded
                                reads.clear();frames.clear();t0=perf_counter();p=pack_contextual_progressive_advisory(full.wire);pack_ms=(perf_counter()-t0)*1000
                                t0=perf_counter();back=unpack_contextual_progressive_advisory(compact.wire);unpack_ms=(perf_counter()-t0)*1000
                                assert p==compact and back==full.wire and not reads and not frames
                                codec.append(dict(pack_ms=pack_ms,unpack_ms=unpack_ms))
                                assert not port._SESSION.get().events and not port._SESSION.get().windows
                            rows.append(dict(split_residual_sources=split,native_c=source.fingerprint,engine=engine,plans=sum(len(c.requests)for c in contexts),
                                methods={k:{f:median(z[f]for z in v)for f in v[0]}for k,v in stats.items()},
                                codec={f:median(v[f]for v in codec)for f in codec[0]}))
                    assert published==[]
                assert stock==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and body.dumps()==raw
    return dict(panels=rows,repeats=3,component='readout_neutral_only',physical_ticks_added=0,semantic_claim=False,all_shared_bytes_paid=True)

def python_codec_peak():
    # Separate diagnostic from CPU timing: Python allocator peak only, not RSS,
    # native arrays, the HKB owner or full organism memory.
    import tracemalloc
    from ..hkb.contract import decode
    out=[]
    for split in (False,True):
        body,c=setup(split=split)
        for engine,contexts in (('single',c[:1]),('multi',c)):
            full=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine).wire
            compact=pack_contextual_progressive_advisory(full).wire
            row=dict(split=split,engine=engine,full_bytes=len(full),compact_bytes=len(compact))
            for name,f in (('full_decode',lambda:decode(full,8<<20)),('pack',lambda:pack_contextual_progressive_advisory(full)),
                          ('unpack',lambda:unpack_contextual_progressive_advisory(compact))):
                tracemalloc.start();v=f();row[name+'_peak']=tracemalloc.get_traced_memory()[1];tracemalloc.stop();del v
            out.append(row)
    return out

def compression_controls():
    # Strong off-the-shelf pure transport control, not a supported observer
    # format or source proof. No claims about network compression negotiation.
    import gzip
    result=[]
    for split in (False,True):
        body,c=setup(split=split)
        for engine,contexts in (('single',c[:1]),('multi',c)):
            full=issue_contextual_progressive_advisory(body,contexts=contexts,engine=engine).wire
            compact=pack_contextual_progressive_advisory(full).wire
            row=dict(split=split,engine=engine,full_bytes=len(full),compact_bytes=len(compact),methods={})
            for name,wire in (('full',full),('compact',compact)):
                for level in (1,6,9):
                    stats=[]
                    for _ in range(5):
                        start=process_time();z=gzip.compress(wire,compresslevel=level,mtime=0);cm=(process_time()-start)*1000
                        start=process_time();back=gzip.decompress(z);dm=(process_time()-start)*1000
                        assert back==wire
                        stats.append(dict(bytes=len(z),compress_cpu_ms=cm,decompress_cpu_ms=dm))
                    row['methods'][name+'_gzip_'+str(level)]={k:median(r[k]for r in stats)for k in stats[0]}
            result.append(row)
    return result

if __name__=='__main__':
    import sys
    peak='--peak'in sys.argv;compression='--compression'in sys.argv
    data=python_codec_peak()if peak else compression_controls()if compression else bench()
    name='N60_PYTHON_PEAK.json'if peak else'N60_COMPRESSION_CONTROLS.json'if compression else'N60_RESULTS.json'
    p=Path(__file__).with_name(name);p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n');print(p,sha256(p.read_bytes()).hexdigest())
