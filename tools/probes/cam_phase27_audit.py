"""Audit native graph temporal contributions separately from association edges."""
import argparse,json,statistics
from collections import Counter
from pathlib import Path


def audit(current,parent):
    totals={};parent_by={(x["seed"],x["order"]):x for x in parent["fixtures"]}
    comparisons=0
    for r in current["fixtures"]:
        order=r["order"];base=r["arms"]["default"];p=parent_by[(r["seed"],order)]["arms"]["default"]
        # Exact source snapshot digest and process-specific query receipt
        # transport identities can differ across fresh runs; compare actual
        # physical exposure, native resident vectors/slots/graphs/PPR.
        for key in ("ticks","cortex_tick","training_updates","resident_ids","resident_graph","native_ppr",
                    "episode_bank_sha256","dht_bank_sha256","slot_sha256","concepts_sha256"):
            assert base[key]==p[key],key
        comparisons+=1
        modes=totals.setdefault(order,{})
        for name,arm in r["arms"].items():
            m=modes.setdefault(name,Counter())
            assert all(arm[k]==base[k] for k in ("ticks","cortex_tick","training_updates","episode_bank_sha256","dht_bank_sha256","slot_sha256","concepts_sha256"))
            assert arm["query_receipts"]==base["query_receipts"]
            receipts=arm["dht_receipts"]
            for x in receipts:
                ep=x["ep_id"];prev=x["selected_temporal_predecessor"];proof=x["proved_predecessor"]
                prior=[y for y in receipts if y["ep_id"]<ep and y["chronology"]["source_sha256"]==x["chronology"]["source_sha256"]
                       and y["chronology"]["trajectory_id"]==x["chronology"]["trajectory_id"]
                       and y["chronology"]["step"]+1==x["chronology"]["step"]
                       and y["chronology"]["tick"]==x["chronology"]["previous_tick"]]
                assert proof==(prior[0]["ep_id"] if len(prior)==1 else None)
                if name=="provenance_only":assert prev==proof
                elif name=="no_temporal":assert prev is None
                if prev is not None:
                    assert x["actual_inbound_temporal_weight"]>=.45
                    m["actual_temporal_contributions"]+=1
                    m["proved_temporal_contributions"]+=int(prev==proof)
                    m["unsupported_temporal_contributions"]+=int(prev!=proof)
            a=arm["resident_graph"];b=base["resident_graph"]
            edge_keys={(i,j) for graph in (a,b) for i,adj in graph.items() for j in adj}
            m["changed_graph_edge_weights"]+=sum(a.get(i,{}).get(j)!=b.get(i,{}).get(j) for i,j in edge_keys)
            m["changed_ppr_rows"]+=sum(v!=q for v,q in zip(arm["native_ppr"],base["native_ppr"],strict=True))
            by={x["seed_episode_id"]:x["result"] for x in arm["native_ppr"]};pos=r["positions"]
            for i,old in enumerate(pos):
                if old>=6:continue
                j=pos.index(old+2);ids=by[i]["ranked_episode_ids"]
                m["true_next_cases"]+=1;m["true_next_top3"]+=int(j in ids)
                m["true_next_rr_sum"]+=1/(ids.index(j)+1) if j in ids else 0
            if name=="provenance_only":
                m["same_graph_as_no_temporal"]+=int(a==r["arms"]["no_temporal"]["resident_graph"])
                m["same_ppr_as_no_temporal"]+=int(arm["native_ppr"]==r["arms"]["no_temporal"]["native_ppr"])
    e=current["eviction"]["arms"]["provenance_only"]
    assert e["resident_ids"]==[7] and all(x["selected_temporal_predecessor"] is None for x in e["dht_receipts"])
    return dict(status="AUDITED_NATIVE_DHT_TEMPORAL_CONTRIBUTION",source_sha256=current["fixtures"][0]["source_sha256"],
        parent_source_sha256=parent["fixtures"][0]["source_sha256"],parent_default_comparisons=comparisons,
        orders={o:{k:dict(m) for k,m in x.items()} for o,x in totals.items()},eviction_protected=8,
        release_permitted=False,G3_tested=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--current",type=Path,required=True);p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(json.loads(a.current.read_text()),json.loads(a.parent.read_text()))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
