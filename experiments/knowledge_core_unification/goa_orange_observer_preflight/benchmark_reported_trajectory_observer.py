"""Actual CSA42 and independent endpoint-audit/stock metadata costs."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from .test_reported_trajectory_observer import request,run
from .test_typed_observer_dispatch import neutral
from .test_contrastive_observer import actual
from .typed_observer_dispatch import commit_typed_observer_request
from ..hkb.body import KnowledgeBody,Frame
from ..hkb.contract import encode,decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.current_report_trajectory import current_report_trajectories
from ..goa_orange_integration.reported_trajectory_advisory import _clean_path
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((p,fw(f)));return f
    def wire(f):
        frames.append(f);return fw(f)
    for seed,missing in ((56041,False),(56043,True),(56047,True)):
        b,r,v=fixture(seed=seed,contexts=5,groups=8,missing=missing);raw=b.dumps();ns=b._owner.namespace
        paths=(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
        reqs=tuple(request(b,r,paths,mode=m)for m in ('integer_cached','direct'))
        docs=tuple(decode(z.wire,8<<20)for z in reqs);assert docs[0]['trajectories']==docs[1]['trajectories']
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                natives=[]
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for req,doc in zip(reqs,docs,strict=True):
                        commit=commit_typed_observer_request(req);elapsed={k:[]for k in ('stock','audited_observer')};trace={};previous=None
                        for _ in range(3):
                            for name,fn in (('stock',lambda:current_report_trajectories(b,ns,r,paths,mode=req.mode)),('audited_observer',lambda:run(b,req,a,commit))):
                                reads.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();x=fn();elapsed[name].append((perf_counter()-start)*1000)
                                signature=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                                if name in trace:assert trace[name]==signature
                                trace[name]=signature
                                if name=='stock':
                                    assert encode(tuple(_clean_path(z)for z in x.results))==encode(doc['trajectories']) and x.hkb_calls==signature[0] and x.frame_bytes==signature[2]
                                else:
                                    neutral(x);assert x.native.native_c_fingerprint==cue.fingerprint and x.external_source_calls==signature[0]
                                    assert x.external_source_bytes==signature[2]+doc['total_counts']['raw_source_bytes']
                                    if previous is not None:assert previous==x
                                    previous=x
                            assert trace['audited_observer'][0]==2*trace['stock'][0] and doc['batch_counts']==doc['independent_endpoint_counts']
                        natives.append(previous.native)
                        rows.append(dict(seed=seed,missing=missing,mode=req.mode,cue=cue.fingerprint,wire_bytes=len(req.wire),
                            stock_hkb_calls=trace['stock'][0],observer_hkb_calls=trace['audited_observer'][0],
                            stock_serializations=trace['stock'][1],observer_serializations=trace['audited_observer'][1],
                            stock_frame_bytes=trace['stock'][2],observer_frame_bytes=trace['audited_observer'][2],
                            stock_raw_source_reads=doc['batch_counts']['raw_source_reads'],observer_raw_source_reads=doc['total_counts']['raw_source_reads'],
                            stock_raw_source_bytes=doc['batch_counts']['raw_source_bytes'],observer_raw_source_bytes=doc['total_counts']['raw_source_bytes'],
                            inequalities=sum(not z['independent_exact_equal_to_common'] for z in doc['trajectories']),direct_inequalities=sum(not z['direct_exact_equal_to_common']for z in doc['trajectories']),
                            median_ms={k:median(v)for k,v in elapsed.items()}))
                    assert all(v==natives[0]for v in natives)and not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,factual_composition_verified=False,
        totals={k:sum(r[k]for r in rows)for k in ('stock_hkb_calls','observer_hkb_calls','stock_serializations','observer_serializations',
            'stock_frame_bytes','observer_frame_bytes','stock_raw_source_reads','observer_raw_source_reads','stock_raw_source_bytes','observer_raw_source_bytes')},
        aggregate_ms={k:sum(r['median_ms'][k]for r in rows)for k in ('stock','audited_observer')})

if __name__=='__main__':
    out=bench();p=Path(__file__).with_name('N56_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
