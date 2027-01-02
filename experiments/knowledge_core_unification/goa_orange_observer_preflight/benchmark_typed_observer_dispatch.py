"""Actual shared stock metadata and source-accounting parity, no activation."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from .test_typed_observer_dispatch import fixtures,neutral
from .test_contrastive_observer import actual
from .typed_observer_dispatch import commit_typed_observer_request,inspect_typed_current_observer
from ..hkb.body import KnowledgeBody,Frame
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def run():
    entries,memo=fixtures();raw={id(b):b.dumps()for b,_,_ in entries};rows=[];read=KnowledgeBody.read;fw=Frame.wire;reads=[];frames=[]
    def logged(body,p):
        f=read(body,p);reads.append((p,fw(f)));return f
    def wire(f):
        frames.append(f);return fw(f)
    try:
        with actual(53041)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                natives=[]
                with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                    for b,r,stock in entries:
                        elapsed={k:[]for k in ('direct','dispatcher','commit')};traces={}
                        for rep in range(3):
                            reads.clear();frames.clear()
                            with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                start=perf_counter();commit=commit_typed_observer_request(r);elapsed['commit'].append((perf_counter()-start)*1000)
                            assert not reads and not frames
                            values={}
                            for name,fn in (('direct',lambda:stock(a)),('dispatcher',lambda:inspect_typed_current_observer(b,request=r,commitment=commit,receiver=a))):
                                reads.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();z=fn();elapsed[name].append((perf_counter()-start)*1000)
                                signature=(len(reads),len(frames),sum(len(p)+len(w)for p,w in reads),sha256(b''.join(p+w for p,w in reads)).hexdigest())
                                if name in traces:assert traces[name]==signature
                                traces[name]=signature;values[name]=z
                            direct=values['direct'];dispatch=values['dispatcher'];neutral(dispatch)
                            assert direct==dispatch.inspection and traces['direct']==traces['dispatcher']
                            assert dispatch.external_source_calls==signature[0] and dispatch.external_source_bytes==signature[2]
                            assert dispatch.native.native_c_fingerprint==cue.fingerprint
                        natives.append(dispatch.native)
                        rows.append(dict(kind=dispatch.request_kind,requested_engine=dispatch.requested_engine,cue=cue.fingerprint,
                            wire_bytes=len(r.wire),source_calls=signature[0],frame_serializations=signature[1],source_bytes=signature[2],
                            median_ms={k:median(v)for k,v in elapsed.items()}))
                    assert all(v==natives[0]for v in natives)and not port._SESSION.get().events and not port._SESSION.get().windows
                assert published==[]
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages
        assert all(b.dumps()==raw[id(b)]for b,_,_ in entries)
    finally:memo.close()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,semantic_match_verified=False,
        aggregate_ms={k:sum(r['median_ms'][k]for r in rows)for k in ('direct','dispatcher','commit')},
        source_panel_totals={k:sum(r[k]for r in rows)for k in ('source_calls','frame_serializations','source_bytes')})

if __name__=='__main__':
    out=run();p=Path(__file__).with_name('N53_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
