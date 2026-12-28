"""Independent actual version interval/supersession oracle and native graph parity."""
import argparse,json,statistics
from pathlib import Path
from tools.probes.cam_native_phase26 import independent_ppr

def oracle(records,key,v,t):
    known={r["record_id"]:r for r in records if r["key"]==key and r["acquired_at"]<=t}
    if not known:return dict(status="unknown",value=None,supporting_records=[],conflicting_values=[],reason="no_acquired_evidence")
    candidates=[r for r in known.values() if r["valid_from"]<=v and (r["valid_until"] is None or v<r["valid_until"])]
    if not candidates:return dict(status="unknown",value=None,supporting_records=[],conflicting_values=[],reason="no_applicable_validity")
    suppressed=set()
    for r in candidates:
        todo=list(r["supersedes"])
        while todo:
            p=todo.pop()
            if p not in suppressed:suppressed.add(p);todo.extend(known[p]["supersedes"])
    active=[r for r in candidates if r["record_id"] not in suppressed]
    ids=sorted(r["record_id"] for r in active);values=sorted({r["value"] for r in active if r["value"] is not None})
    has_unknown=any(r["value"] is None for r in active)
    if not values:return dict(status="unknown",value=None,supporting_records=ids,conflicting_values=[],reason="explicit_unknown")
    if len(values)!=1 or has_unknown:return dict(status="conflict",value=None,supporting_records=ids,conflicting_values=values,
        reason="unknown_conflicts_with_assertion" if has_unknown else "contradictory_assertions")
    return dict(status="known",value=values[0],supporting_records=ids,conflicting_values=[],reason="")

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[]
    for r in rows:
        records=[b["record"] for b in r["bindings"]];assert len(records)==r["load"]
        by_id={b["record"]["record_id"]:b["episode_id"] for b in r["bindings"]}
        assert len(by_id)==len(set(by_id.values()))==r["load"]
        for b,c in zip(r["bindings"],r["chronology"],strict=True):
            assert b["record"]["acquired_at"]==c["terminal_tick"] and b["chronology"]==c["chronology"] and c["stored"]
        counts={}
        for q in r["metadata_queries"]:
            expected=oracle(records,r["keys"][q["key"]],q["valid_at"],q["known_at"])
            assert expected==q["result"]
            counts[expected["status"]]=counts.get(expected["status"],0)+1
        adj={int(i):{int(j):w for j,w in vs.items()} for i,vs in r["resident_edges"].items()}
        nonempty=0;unknown=0;rounded_tie_orders=0
        for q in r["native"]:
            keys=r["keys"] if q["mode"]=="graph" else [r["keys"][q["key"]]]
            decisions=[oracle(records,k,q["valid_at"],q["known_at"]) for k in keys]
            allowed={by_id[x] for d in decisions if d["status"]=="known" for x in d["supporting_records"]}
            assert allowed==set(q["decision"]["allowed_ids"])
            actual=q["direct"];ppr=q["ppr"]
            assert set(actual["top_episode_ids"])<=allowed
            expected=independent_ppr(adj,zip(actual["top_episode_ids"],actual["top_scores"]),allowed)
            actual_rank=list(zip(ppr["ranked_episode_ids"],ppr["ranked_scores"],strict=True))
            if expected!=actual_rank:
                # Independent accumulation can order equal rounded scores
                # differently. Native scan/compiled output must remain exact
                # including order (checked in the actual native probe).
                assert dict(expected)==dict(actual_rank) and [v for _,v in expected]==[v for _,v in actual_rank]
                rounded_tie_orders+=1
            assert set(ppr["multi_hop_chain_ids"])<=allowed and not ppr["concept_chain"]
            if not allowed:unknown+=1;assert not actual["top_episode_ids"] and not ppr["ranked_episode_ids"]
            if ppr["ranked_episode_ids"]:nonempty+=1
        assert r["eviction"]["before"]["status"]=="known" and r["eviction"]["after"]["status"]=="known_not_resident" and not r["eviction"]["after"]["allowed_ids"]
        samples.append(dict(seed=r["seed"],load=r["load"],metadata=len(r["metadata_queries"]),status=counts,
            native_pairs=len(r["native"]),native_empty_eligible=unknown,ppr_nonempty=nonempty,independent_rounded_tie_orders=rounded_tie_orders,
            training_ticks=r["training_ticks"],build_seconds=r["build_seconds"],derived_index_accounted_bytes=r["derived_index_accounted_bytes"],
            median_metadata_seconds={k:statistics.median(v) for k,v in r["timing"].items()}))
    return dict(status="AUDITED_NATIVE_EXACT_BITEMPORAL_BITMAP",source_sha256=rows[0]["source_sha256"],samples=samples,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
