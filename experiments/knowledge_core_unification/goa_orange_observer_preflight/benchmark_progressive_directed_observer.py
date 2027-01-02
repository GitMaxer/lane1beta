"""Actual HKB and stock observe metadata, not neural activation or semantic claim."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
from .test_progressive_directed_observer import current,observe,neutral
from .test_contrastive_observer import actual
from ..hkb.body import KnowledgeBody,Frame
from ..goa_orange_integration.progressive_directed_advisory import issue_progressive_directed_advisory
from ..goa_orange_integration.current_progressive_directed import rank_current_progressive_directed
from ..goa_orange_integration.current_contrastive_atlas import rank_current_contrastive
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port

def run():
    rows=[];read=KnowledgeBody.read;fw=Frame.wire
    for seed in (52041,52043,52047):
        b,args,_=current(seed);raw=b.dumps();counts=[];frames=[]
        exact=rank_current_contrastive(b,**{k:v for k,v in args.items()if k!='budget_bits'})
        def logged(body,p):
            f=read(body,p);counts.append((p,fw(f)));return f
        def wire(f):
            frames.append(f);return fw(f)
        with actual(seed+100)as(q,a,h,other,weight_sha):
            before=q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint()
            for cue in (h,other):
                for engine in ('round','step'):
                    kw=args|dict(engine=engine)
                    advisory=issue_progressive_directed_advisory(b,**kw).wire
                    base=rank_current_progressive_directed(b,**kw)
                    assert all(v.lower<=a.distance<=v.upper for a,v in zip(exact.rows,base.rows))
                    if base.numeric_winner:assert base.numeric_winner==exact.numeric_order[0]
                    elapsed={k:[]for k in ('rank','advisory','observer')};traces={}
                    with rr.role_session(q,a.bank,source=cue,mode='observe',record_dendrites=False)as published:
                        for repeat in range(3):
                            for name,fn in (('rank',lambda:rank_current_progressive_directed(b,**kw)),('advisory',lambda:issue_progressive_directed_advisory(b,**kw)),('observer',lambda:observe((b,kw,advisory),a))):
                                counts.clear();frames.clear()
                                with patch.object(KnowledgeBody,'read',logged),patch.object(Frame,'wire',wire):
                                    start=perf_counter();z=fn();elapsed[name].append((perf_counter()-start)*1000)
                                signature=(len(counts),len(frames),sum(len(p)+len(w)for p,w in counts),sha256(b''.join(p+w for p,w in counts)).hexdigest())
                                if name in traces:assert traces[name]==signature
                                traces[name]=signature
                                if name=='rank':assert z==base
                                elif name=='advisory':assert z.wire==advisory
                                else:
                                    neutral(z);assert z.native.native_c_fingerprint==cue.fingerprint and z.ranking.numeric_winner==base.numeric_winner
                                    assert z.external_source_calls==signature[0] and z.external_source_bytes==signature[2]
                        assert len(set(traces.values()))==1
                        assert not port._SESSION.get().events and not port._SESSION.get().windows
                        cold=observe((KnowledgeBody.loads(raw),kw,advisory),a);assert cold==z
                    assert published==[]
                    rows.append(dict(seed=seed,engine=engine,cue=cue.fingerprint,winner=base.numeric_winner,possible=len(base.possible),wire_bytes=len(advisory),
                        trace_bytes=len(base.refinement_records),final_cell_bytes=base.cell_wire_bytes,logical_bits=base.logical_cell_bits,
                        rounds=base.rounds,evaluations=base.evaluations,read_calls=signature[0],frame_serializations=signature[1],source_bytes=signature[2],
                        median_ms={k:median(v)for k,v in elapsed.items()}))
            assert before==(q.chemistry.tick,q.moe_cortex.global_clock_tick,weight_sha(q),a.bank.fingerprint())and not a.bank.pages and raw==b.dumps()
    return dict(panels=rows,repeats=3,zero_native_ticks=True,zero_native_dose=True,semantic_match_verified=False,
        aggregate_ms={k:sum(r['median_ms'][k]for r in rows)for k in ('rank','advisory','observer')},
        source_panel_totals={k:sum(r[k]for r in rows)for k in ('read_calls','frame_serializations','source_bytes')},
        engine_totals={engine:{k:sum(r[k]for r in rows if r['engine']==engine)for k in ('trace_bytes','final_cell_bytes','logical_bits','rounds','evaluations')}for engine in ('round','step')})

if __name__=='__main__':
    out=run();p=Path(__file__).with_name('N52_RESULTS.json');p.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='panels'},indent=2))
