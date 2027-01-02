"""One acquisition vs independent source reread: actual HKB/stock metadata.
Python tracemalloc peak is measured separately from timing, not process RSS.
"""
import json,gc,tracemalloc
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
from unittest.mock import patch
from .test_captured_trajectory_observer import captured_request,run
from .test_reported_trajectory_observer import request as independent_request
from .test_typed_observer_dispatch import neutral
from .test_contrastive_observer import actual
from .typed_observer_dispatch import commit_typed_observer_request
from ..hkb.body import KnowledgeBody,Frame,_receipt
from ..hkb.contract import encode,decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.test_cross_space import witness
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((p,fw(f)));return f
    def wire(f):
        frames.append(f);return fw(f)
    for seed,missing,conflict in ((57041,False,False),(57043,True,False),(57047,True,True)):
        b,r,v=fixture(seed=seed,contexts=5,groups=8,missing=missing);ns=b._owner.namespace
        if conflict:
            b.write(witness('ctx0','observer','other',v[0,1],'conflict-group',labels=r[0].labels,source='n57-benchmark-conflict',event=r[0].event))
            for sid in tuple(b._active):
                if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
        raw=b.dumps();paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for mode in ('integer_cached','direct'):
                        reqs=(independent_request(b,r,paths,mode=mode),captured_request(b,r,paths,mode=mode,max_reads=5))
                        docs=tuple(decode(z.wire,8<<20)for z in reqs)
                        assert docs[0]['trajectories']==docs[1]['trajectories']
                        assert docs[0]['batch_counts']==docs[1]['batch_counts']==docs[1]['captured_endpoint_counts']
                        for x,y in zip(docs[0]['endpoints'],docs[1]['endpoints'],strict=True):
                            assert all(x[k]==y[k]for k in ('context','status','receipt','values','cost'))
                            if x['refused_frame']:
                                assert x['refused_frame']['frame_wire']==y['captured_frame_wire']
                                assert {k:v for k,v in x['refused_frame'].items()if k!='frame_wire'}==y['refused_frame']
                        commits=tuple(commit_typed_observer_request(z)for z in reqs)
                        elapsed={k:[]for k in ('reread','capture')};cpu={k:[]for k in elapsed};traces={};peaks={};prev={}
                        for rep in range(3):
                            order=(0,1)if rep%2==0 else(1,0)
                            for i in order:
                                name=('reread','capture')[i];req=reqs[i];commit=commits[i];doc=docs[i]
                                reads.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();cs=process_time();z=run(b,req,a,commit);cpu[name].append((process_time()-cs)*1000);elapsed[name].append((perf_counter()-start)*1000)
                                neutral(z);signature=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                                if name in traces:assert traces[name]==signature and prev[name]==z
                                traces[name]=signature;prev[name]=z
                                t=doc['total_counts'];assert z.external_source_calls==signature[0]==t['hkb_calls']and z.external_source_bytes==signature[2]+t['raw_source_bytes']
                            assert prev['capture'].native==prev['reread'].native and prev['capture'].inspection.trajectories==prev['reread'].inspection.trajectories
                        # Peak Python allocations measured on separate runs,
                        # no instrumentation lists or timings in this arm.
                        for i,name in enumerate(('reread','capture')):
                            gc.collect();tracemalloc.start()
                            z=run(b,reqs[i],a,commits[i]);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                            assert z==prev[name];peaks[name]=peak
                        assert prev['capture'].external_source_calls==5 and traces['capture'][1]==5
                        assert (prev['capture'].native is None) if conflict else (prev['capture'].native.native_c_fingerprint==cue.fingerprint)
                        rows.append(dict(seed=seed,missing=missing,conflict=conflict,mode=mode,cue=cue.fingerprint,
                            methods={name:dict(hkb_calls=traces[name][0],frame_serializations=traces[name][1],frame_bytes=traces[name][2],
                                raw_source_reads=docs[i]['total_counts']['raw_source_reads'],raw_source_bytes=docs[i]['total_counts']['raw_source_bytes'],
                                advisory_wire_bytes=len(reqs[i].wire),median_ms=median(elapsed[name]),median_cpu_ms=median(cpu[name]),
                                python_traced_peak_bytes=peaks[name])for i,name in enumerate(('reread','capture'))},
                            captured_frame_wire_bytes=sum(len(bytes.fromhex(z['captured_frame_wire']))for z in docs[1]['endpoints']if z['captured_frame_wire']is not None)))
                    assert not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,factual_composition_verified=False,
        totals={name:{k:sum(r['methods'][name][k]for r in rows)for k in ('hkb_calls','frame_serializations','frame_bytes','raw_source_reads','raw_source_bytes','median_ms','median_cpu_ms','advisory_wire_bytes','python_traced_peak_bytes')}for name in ('reread','capture')},
        peak_definition='separate Python tracemalloc traced allocation peak; not RSS')

if __name__=='__main__':
    out=bench();p=Path(__file__).with_name('N57_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
