"""Actual source-issued and receiver-replayed full vs conditional wire costs."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter,process_time
from unittest.mock import patch
from .test_compact_trajectory_observer import run
from .test_typed_observer_dispatch import neutral
from .test_contrastive_observer import actual
from .typed_observer_dispatch import CapturedTrajectoryObserverRequest,CompactCapturedTrajectoryObserverRequest,commit_typed_observer_request
from ..hkb.body import KnowledgeBody,Frame,_receipt
from ..hkb.contract import decode
from ..goa_orange.test_current_report_relation_atlas import fixture
from ..goa_orange.test_cross_space import witness
from ..goa_orange_integration.reported_trajectory_advisory import issue_captured_reported_trajectory_advisory
from ..goa_orange_integration.compact_captured_trajectory_advisory import issue_compact_captured_trajectory_advisory
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def bench():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((p,fw(f)));return f
    def wire(f):
        frames.append(f);return fw(f)
    for seed,missing,conflict,small in ((58051,False,False,False),(58053,True,False,False),(58057,True,True,False),(58059,False,False,True)):
        b,r,v=fixture(seed=seed,contexts=3 if small else 5,groups=2 if small else 8,missing=missing);ns=b._owner.namespace
        if conflict:
            b.write(witness('ctx0','observer','other',v[0,1],'conflict-group',labels=r[0].labels,source='n58-benchmark-conflict',event=r[0].event))
            for sid in tuple(b._active):
                if sid.startswith('ctx1:'):b.revoke(_receipt(b._active[sid][0]))
        raw=b.dumps();paths=(('ctx0','ctx1'),)if small else(('ctx0','ctx1','ctx2'),)if conflict else(('ctx0','ctx1','ctx2'),('ctx2','ctx1','ctx0'),('ctx3','ctx1','ctx4','ctx2'))
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for mode in ('integer_cached','direct'):
                        kwargs=dict(namespace=ns,requests=r,paths=paths,mode=mode)
                        names=('full','supplied','local');tim={k:dict(sender=[],receiver=[],sender_cpu=[],receiver_cpu=[])for k in names};prev={};costs={}
                        for rep in range(3):
                            order=names[rep:]+names[:rep]
                            for name in order:
                                reads.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();cs=process_time()
                                    if name=='full':
                                        issued=issue_captured_reported_trajectory_advisory(b,**kwargs)
                                        req=CapturedTrajectoryObserverRequest(**kwargs,wire=issued.wire)
                                        paid=len(issued.wire);shared=0;compact=len(issued.wire)
                                    else:
                                        issued=issue_compact_captured_trajectory_advisory(b,**kwargs);p=issued.transport
                                        inventory=p.inventory_wire if name=='supplied'else None
                                        replay='supplied_inventory'if name=='supplied'else'local_replay'
                                        req=CompactCapturedTrajectoryObserverRequest(**kwargs,wire=p.wire,replay_mode=replay,shared_inventory=inventory)
                                        shared=0 if inventory is None else len(inventory);compact=len(p.wire);paid=compact+shared
                                    tim[name]['sender'].append((perf_counter()-start)*1000);tim[name]['sender_cpu'].append((process_time()-cs)*1000)
                                doc=decode(issued.wire,8<<20)if name=='full'else decode(issued.transport.wire,8<<20)['payload']
                                sender=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                                source=doc['total_counts'];assert sender[0]==sender[1]==issued.actual_source_calls and issued.actual_source_bytes==sender[2]+source['raw_source_bytes']
                                reads.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();cs=process_time();z=run(b,req,a,commit_typed_observer_request(req))
                                    tim[name]['receiver'].append((perf_counter()-start)*1000);tim[name]['receiver_cpu'].append((process_time()-cs)*1000)
                                receiver=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                                neutral(z);assert sender==receiver and z.external_source_calls==receiver[0]and z.external_source_bytes==issued.actual_source_bytes
                                if name in prev:assert prev[name]==z
                                prev[name]=z;costs[name]=dict(hkb_calls=sender[0]+receiver[0],frame_serializations=sender[1]+receiver[1],
                                    frame_bytes=sender[2]+receiver[2],raw_source_reads=2*source['raw_source_reads'],raw_source_bytes=2*source['raw_source_bytes'],
                                    paid_wire_bytes=paid,compact_wire_bytes=compact,shared_inventory_bytes=shared)
                            assert prev['full'].inspection==prev['supplied'].inspection.inspection==prev['local'].inspection.inspection
                            assert all(g.native==prev['full'].native for g in prev.values())
                        assert (prev['full'].native is None)if conflict else(prev['full'].native.native_c_fingerprint==cue.fingerprint)
                        rows.append(dict(seed=seed,missing=missing,conflict=conflict,small=small,mode=mode,cue=cue.fingerprint,
                            methods={name:dict(costs[name],**{k+'_median_ms':median(t)for k,t in tim[name].items()})for name in names}))
                    assert not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,factual_composition_verified=False,
        totals={name:{k:sum(r['methods'][name][k]for r in rows)for k in ('hkb_calls','frame_serializations','frame_bytes','raw_source_reads','raw_source_bytes',
            'paid_wire_bytes','compact_wire_bytes','shared_inventory_bytes','sender_median_ms','receiver_median_ms','sender_cpu_median_ms','receiver_cpu_median_ms')}for name in ('full','supplied','local')})

if __name__=='__main__':
    out=bench();p=Path(__file__).with_name('N58_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
