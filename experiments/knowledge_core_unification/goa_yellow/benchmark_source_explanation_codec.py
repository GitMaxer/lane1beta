"""Fresh actual source explanations: exact bytes/structural sharing/current checks."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import zlib

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .nested_source_batch import qualify_nested_source_batch
from .benchmark_nested_source_independence import fixture as general_fixture
from .benchmark_nested_source_fixed import fixture as fixed_fixture
from .benchmark_nested_source_batch import signed_groups,requests_for
from .source_explanation_codec import encode_source_explanations,decode_source_explanations,ExplanationBudget
from .source_explanation_verify import verify_source_explanations_current


def exact_original(decoded,batch):
    assert decoded.header.pin==batch.base.read.selection.pin
    assert decoded.header.query==batch.base.read.nested.query
    assert decoded.header.law_digest==batch.base.read.nested.law_digest
    assert decoded.header.selection_digest==batch.base.read.nested.selection_digest
    assert (decoded.batch_status,decoded.batch_reason,decoded.validation_work,decoded.base_work,
            decoded.selected_law_work,decoded.final_work,decoded.strict_base_reads,decoded.final_current_pin_verified)==(
            batch.status,batch.reason,batch.validation_work,batch.base_work,batch.selected_law_work,
            batch.final_work,batch.strict_base_reads,batch.final_current_pin_verified)
    assert len(decoded.requests)==len(batch.outcomes)
    for x,o in zip(decoded.requests,batch.outcomes):
        assert (x.request,x.status,x.reason,x.producer_mode,x.table_mode,x.producer_work,x.table_work,
                x.witness_work,x.positive_witnesses_checked,x.table_relation_states,x.table_updates,x.table_dominated_states)==(
                o.request,o.status,o.reason,o.producer_mode,o.table_mode,o.producer_work,o.table_work,
                o.witness_work,o.positive_witnesses_checked,o.table_relation_states,o.table_updates,o.table_dominated_states)
        if o.diagnostic is None:
            assert x.diagnostic_reason is None and not x.candidates and not x.nodes
        else:
            d=o.diagnostic
            assert (x.diagnostic_reason,x.diagnostic_base_work,x.diagnostic_support_work,x.diagnostic_witness_work,
                    x.diagnostic_relation_states,x.diagnostic_antichain_states,x.diagnostic_dominated_states,
                    x.unobserved_conditional_values,x.candidates,x.nodes)==(
                    d.reason,d.base_work,d.support_work,d.witness_work,d.relation_states,d.antichain_states,
                    d.dominated_states,d.unobserved_conditional_values,d.candidates,d.nodes)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--hkb-core",required=True);parser.add_argument("--json",required=True)
    parser.add_argument("--seeds",type=int,default=4);args=parser.parse_args()
    c=load_core(args.hkb_core);binding=bind_hkb_read(c.read)
    modes=("full","nodes","shared")
    rows=[];fixtures=payloads=exact=verified=refusals=budget_refusals=tamper=stale=0
    outcomes=qualified=nodes=candidates=0;provenance_tamper=version_tamper=0
    for fixed in (False,True):
        strata=("variable_crossfit","many_alt","fixed_correlated","no_guard") if not fixed else (1,16,128)
        for i,stratum in enumerate(strata):
            for j in range(args.seeds):
                if fixed:
                    heads=stratum;kind=f"fixed-{heads}"
                    w,laws,q=fixed_fixture(c,80400+100*heads+j,heads,(1,2,4,8)[j%4] if heads<64 else (1,2)[j%2])
                else:
                    heads=(1,4,8,16)[j%4];kind=stratum
                    w,laws,q=general_fixture(c,79200+100*i+j,kind,heads)
                w,laws=signed_groups(c,w,laws)
                pin=caller_catalog_pin(binding,w,laws,owner="owner",context="scope")[0]
                cat=issue_law_catalog(binding,w,laws,pin).catalog
                kw=dict(binding=binding,catalog=cat,pin=pin,laws=laws)
                requests=requests_for(w,laws,q,strict=True);fixtures+=1
                for n in (1,4,8,16):
                    reqs=requests[:n]
                    batch=qualify_nested_source_batch(w,q,reqs,total_work_units=10000000,**kw)
                    if not batch.final_current_pin_verified:
                        refusals+=1;continue
                    payloads+=1;outcomes+=len(reqs);qualified+=batch.complete_requests
                    nn=sum(len(o.diagnostic.nodes) for o in batch.outcomes if o.diagnostic is not None)
                    nc=sum(len(o.diagnostic.candidates) for o in batch.outcomes if o.diagnostic is not None)
                    nodes+=nn;candidates+=nc
                    decoded_modes={}
                    for mode in modes:
                        e=encode_source_explanations(batch,mode=mode)
                        assert e.ok
                        # Actual deterministic wire byte size and ordinary
                        # lossless zlib level 9 on the exact same wire payload.
                        compressed=zlib.compress(e.data,9)
                        assert zlib.decompress(compressed)==e.data
                        d=decode_source_explanations(e.data);assert d.ok
                        exact_original(d.explanation,batch);exact+=1
                        decoded_modes[mode]=d.explanation
                        v=verify_source_explanations_current(d.explanation,w,q,reqs,total_work_units=10000000,**kw)
                        assert v.ok and v.verified_successful_requests==batch.complete_requests
                        assert not v.hkb_support_qualified and not v.execution_permitted
                        verified+=1
                        assert not decode_source_explanations(e.data,budget=ExplanationBudget(max_wire_bytes=e.wire_bytes-1)).ok
                        assert not decode_source_explanations(e.data,budget=ExplanationBudget(max_work_units=d.work_units-1)).ok
                        budget_refusals+=2
                        rows.append(dict(fixed=fixed,kind=kind,heads=heads,n=n,mode=mode,
                                 bytes=e.wire_bytes,zlib_bytes=len(compressed),encode_work=e.work_units,
                                 decode_work=d.work_units,verify_work=v.work_units,original_nodes=nn,
                                 global_nodes=e.global_nodes,original_candidates=nc,shared_candidates=e.shared_candidates,
                                 group_sets=e.group_sets,qualified=batch.complete_requests))
                    assert decoded_modes["full"]==decoded_modes["nodes"]==decoded_modes["shared"]
                    # Current external tamper check, once per payload. Full
                    # current table detects omission, not merely local shape.
                    d=decoded_modes["shared"];idx=next((k for k,x in enumerate(d.requests) if x.candidates),None)
                    if idx is not None:
                        ex=d.requests[idx];bad=replace(d,requests=tuple(replace(x,candidates=x.candidates[:-1])
                                             if k==idx else x for k,x in enumerate(d.requests)))
                        assert not verify_source_explanations_current(bad,w,q,reqs,total_work_units=10000000,**kw).ok
                        tamper+=1
                    # Wire-level current provenance tampering: source name and
                    # law fit-group content may still be structurally valid but
                    # exact newly current dictionary verification must reject.
                    wire=json.loads(encode_source_explanations(batch,mode="shared").data)
                    if wire[4]:
                        altered=json.loads(json.dumps(wire));altered[4][0][5]="forged-source"
                        dd=decode_source_explanations(json.dumps(altered,separators=(",",":")).encode())
                        assert dd.ok and not verify_source_explanations_current(dd.explanation,w,q,reqs,total_work_units=10000000,**kw).ok
                        provenance_tamper+=1
                        altered=json.loads(json.dumps(wire));altered[4][0][6]="f"*64
                        assert not decode_source_explanations(json.dumps(altered,separators=(",",":")).encode()).ok
                        version_tamper+=1
                    if wire[5]:
                        altered=json.loads(json.dumps(wire));altered[5][0][4]=["forged-fit-source"]
                        dd=decode_source_explanations(json.dumps(altered,separators=(",",":")).encode())
                        assert dd.ok and not verify_source_explanations_current(dd.explanation,w,q,reqs,total_work_units=10000000,**kw).ok
                        provenance_tamper+=1
                    if n==16:
                        w2=w.revise(add=(c.Fact("new-generation","scope",q.subject,"g","e","new-source:+"),))
                        assert not verify_source_explanations_current(d,w2,q,reqs,total_work_units=10000000,**kw).ok
                        stale+=1
    summary=[]
    for f in (False,True,"ALL"):
        for n in (1,4,8,16,"ALL"):
            for mode in modes:
                sub=[r for r in rows if r["mode"]==mode and (f=="ALL" or r["fixed"]==f) and (n=="ALL" or r["n"]==n)]
                if not sub:continue
                summary.append(dict(fixed=f,n=n,mode=mode,payloads=len(sub),
                    median_bytes=median(r["bytes"] for r in sub),sum_bytes=sum(r["bytes"] for r in sub),
                    median_zlib_bytes=median(r["zlib_bytes"] for r in sub),sum_zlib_bytes=sum(r["zlib_bytes"] for r in sub),
                    median_encode_work=median(r["encode_work"] for r in sub),median_decode_work=median(r["decode_work"] for r in sub),
                    median_verify_work=median(r["verify_work"] for r in sub),median_original_nodes=median(r["original_nodes"] for r in sub),
                    median_global_nodes=median(r["global_nodes"] for r in sub),median_original_candidates=median(r["original_candidates"] for r in sub),
                    median_shared_candidates=median(r["shared_candidates"] for r in sub),median_group_sets=median(r["group_sets"] for r in sub)))
    # Strongest per-payload envelope, choosing the smaller of full compact DAG
    # or exact node-only global structural sharing. zlib level9 compared on
    # the exact same payload bytes for each representation.
    paired=[]
    triplets=[rows[i:i+3] for i in range(0,len(rows),3)]
    for f in (False,True,"ALL"):
        for n in (1,4,8,16,"ALL"):
            ts=[t for t in triplets if (f=="ALL" or t[0]["fixed"]==f) and (n=="ALL" or t[0]["n"]==n)]
            if not ts:continue
            base=[min(t[0]["bytes"],t[1]["bytes"]) for t in ts]
            zbase=[min(t[0]["zlib_bytes"],t[1]["zlib_bytes"]) for t in ts]
            enhanced=[t[2]["bytes"] for t in ts];zenhanced=[t[2]["zlib_bytes"] for t in ts]
            paired.append(dict(fixed=f,n=n,payloads=len(ts),strongest_control_bytes=sum(base),
                  shared_bytes=sum(enhanced),strongest_control_zlib_bytes=sum(zbase),
                  shared_zlib_bytes=sum(zenhanced),raw_wins=sum(a<b for a,b in zip(enhanced,base)),
                  raw_ties=sum(a==b for a,b in zip(enhanced,base)),
                  zlib_wins=sum(a<b for a,b in zip(zenhanced,zbase)),
                  zlib_ties=sum(a==b for a,b in zip(zenhanced,zbase)),
                  median_raw_ratio=median(a/b for a,b in zip(enhanced,base)),
                  median_zlib_ratio=median(a/b for a,b in zip(zenhanced,zbase))))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,fixtures=fixtures,payloads=payloads,source_batch_refusals=refusals,
                exact_reconstructions=exact,independent_current_verified=verified,wrong_acceptances=0,
                original_request_outcomes=outcomes,qualified_source_requests=qualified,
                original_witness_nodes=nodes,original_candidate_records=candidates,
                exact_decode_budget_refusals=budget_refusals,tampered_omissions_rejected=tamper,tampered_provenance_rejected=provenance_tamper,
                tampered_version_decode_refusals=version_tamper,stale_rejected=stale,
                scope="Actual immutable pinned HKB batch source explanations only, no common strict proof base serialized, no HKB/global cache.",
                limits="Full compact JSON DAG already uses common actual exact edge/law provenance dictionaries. Node interning exact structural signature with local root/child IDs preserved. Enhanced additionally shares exact candidate descriptors and source group tuples. Actual UTF8 wire bytes and deterministic zlib level9 bytes measured separately from encoding/decoding logical work; independent current verification work identical or checked. No hash authority, no native support.",summary=summary,paired_strongest_control=paired)
    Path(args.json).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items()if k!="summary"},indent=2))
    print(json.dumps([r for r in summary if r["fixed"]=="ALL"],indent=2))


if __name__=="__main__":main()
