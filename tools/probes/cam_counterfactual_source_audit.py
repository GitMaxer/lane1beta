"""Offline independent row audit for native opposite-world source probe."""
import argparse, collections, hashlib, json
from pathlib import Path

ARMS=("unscoped","native","expand")
REGIMES=("immediate","cue_hold4","cue_events4")
WORLDS=("A","B","conflict","unknown","future")

def audit(raw):
    summary=collections.defaultdict(collections.Counter)
    assert raw["status"]=="ACTUAL_NATIVE_COUNTERFACTUAL_SOURCE_DIAGNOSTIC" and not raw["G3_tested"] and not raw["release_permitted"]
    assert len({f["seed"] for f in raw["fixtures"]})==len(raw["fixtures"])
    for f in raw["fixtures"]:
        assert f["initial_restored"] and len(f["chronology"])==len(f["records"])==len(f["specs"])==8
        data=[dict(**r,**{k:v for k,v in s.items() if k not in r}) for r,s in zip(f["records"],f["specs"],strict=True)]
        assert len({r["episode_id"] for r in data})==8
        rows={(r["regime"],r["key"],r["world"]):r for r in f["results"]}
        assert len(rows)==len(f["results"])==30
        for regime in REGIMES:
            for key in range(2):
                block=[rows[regime,key,x] for x in WORLDS]
                assert len({r["prompt"] for r in block})==1
                assert block[0]["expected"]!=block[1]["expected"] and None not in [block[0]["expected"],block[1]["expected"]]
                control=None
                for r in block:
                    valid=[x for x in data if x["key"]==key and x["start"]<=r["valid_at"]<x["end"] and x["acquired"]<=r["known_at"]]
                    values={x["value"] for x in valid};expected=next(iter(values)) if len(values)==1 else None
                    allowed={x["episode_id"] for x in valid} if expected is not None else set()
                    assert r["expected"]==expected and set(r["decision"]["allowed_ids"])==allowed
                    for arm in ARMS:
                        z=r["arms"][arm];free=z["free"];obs=z["observed"];warm=z["warm"]
                        assert len(obs)==len(free["raw_decisions"])>=1
                        assert len(warm)==(0 if regime=="immediate" else 4)
                        for i,w in enumerate(warm):
                            assert w["token_event"]==(regime=="cue_events4")
                            assert w["theta_after"]-w["theta_before"]==int(w["token_event"])
                            assert w["q_sha"]==warm[0]["q_sha"]
                            if i:assert w["tick"]==warm[i-1]["tick"]+1
                        if arm=="unscoped":
                            signature=(warm,obs,free["observed_output"],free["surface_ids"],free["decision_ids"],free["finish_reason"],free["physical_ticks"])
                            if control is None:control=signature
                            assert signature==control,"Unscoped negative control depends on world"
                        else:
                            assert z["decision"]==r["decision"]
                            for w in warm:assert set(w["recalled_ids"])<=allowed
                            for rr in z["receipts"]:
                                if rr.get("kind")=="ppr":
                                    assert set(rr["seeds"]+rr["ranked_ids"]+rr["chain"])<=allowed
                                elif rr.get("kind")=="language":assert set(rr["after"])<=allowed
                                else:assert set(rr["actual_ids"])<=allowed
                            for o in obs:assert set(o["meta"]["mesh_source_episode_ids"])<=allowed
                        first=obs[0];counter=summary[regime,arm];counter["rollouts"]+=1
                        counter["eventful_first"]+=first["eventful"]
                        counter["first_pool_positive"]+=bool(first["meta"]["mesh_source_episode_ids"])
                        counter["first_episodic_context_nonzero"]+=float(first["mesh_context"].get("episodic_norm",0.0))>0
                        counter["first_pool_selected"]+=int(first["tdr"].get("pool_c_selected",0))>0
                        counter["direct_calls"]+=sum("actual_ids" in rr for rr in z["receipts"])
                        counter["inspected"]+=sum(rr.get("actual_inspected_records",0) for rr in z["receipts"])
                        counter["added_buckets"]+=sum(len(rr["added"]) for rr in z["expansions"])
                        counter["warm_recalled"]+=sum(bool(w["recalled_ids"]) for w in warm)
                        counter["physical_ticks"]+=free["physical_ticks"]+len(warm)
                        counter["no_mesh_event"]+=free["finish_reason"]=="no_mesh_event"
                        counter["immediate_eos"]+=free["immediate_eos"]
                        if expected is not None:
                            counter["known"]+=1
                            counter["known_first_pos"]+=bool(first["meta"]["mesh_source_episode_ids"])
                            counter["known_correct"]+=bool(free["completed_correct"])
                            reference=free["canonical_reference"]
                            ids=reference["canonical_token_ids"]
                            assert len(ids)==1 and ids==r["arms"]["unscoped"]["free"]["canonical_reference"]["canonical_token_ids"]
                            eos=reference["positions"][1]["target_id"]
                            target=ids[0]
                            logits=first["logits"];vocab=first["vocab"]
                            gap=logits[vocab.index(eos)]-logits[vocab.index(target)]
                            counter["known_eos_minus_target_sum"]+=gap
                            counter["known_eos_gt_target"]+=gap>0
                            counter["known_target_rank_sum"]+=1+sum(x>logits[vocab.index(target)] for x in logits)
                        else:
                            counter["nonknown"]+=1
                            counter["nonknown_first_pos"]+=bool(first["meta"]["mesh_source_episode_ids"])
                            counter["nonknown_nonempty"]+=bool(free["observed_output"].strip())
                        for o,d in zip(obs,free["raw_decisions"],strict=True):
                            assert o["eventful"]==d["eventful"] and o["q_sha"]==d["query_sha256"]
                            assert o["vocab"][max(range(len(o["logits"])),key=o["logits"].__getitem__)]==d["argmax"]
                for arm in ARMS:
                    a,b=[r["arms"][arm]["free"] for r in block[:2]]
                    summary[regime,arm]["pairs"]+=1
                    summary[regime,arm]["both_correct"]+=bool(a["completed_correct"] and b["completed_correct"])
                    summary[regime,arm]["both_eventful"]+=not a["eventless_decisions"] and not b["eventless_decisions"]
                    ao,bo=[r["arms"][arm]["observed"][0] for r in block[:2]]
                    assert ao["vocab"]==bo["vocab"]
                    summary[regime,arm]["both_first_pool_positive"]+=bool(ao["meta"]["mesh_source_episode_ids"] and bo["meta"]["mesh_source_episode_ids"])
                    summary[regime,arm]["first_logits_different"]+=ao["logits"]!=bo["logits"]
                    summary[regime,arm]["first_query_equal"]+=ao["q_sha"]==bo["q_sha"]
                    summary[regime,arm]["first_argmax_different"]+=a["raw_decisions"][0]["argmax"]!=b["raw_decisions"][0]["argmax"]
                    summary[regime,arm]["both_immediate_eos"]+=a["immediate_eos"] and b["immediate_eos"]
                for r in block:
                    for arm in ARMS:
                        if regime=="cue_events4":
                            sham=rows["cue_hold4",key,r["world"]]["arms"][arm]["warm"]
                            active=r["arms"][arm]["warm"]
                            assert [(w["tick"],w["q_sha"]) for w in sham]==[(w["tick"],w["q_sha"]) for w in active]
    return {f"{regime}/{arm}":dict(c) for (regime,arm),c in summary.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes();data=json.loads(buf);result=dict(status="PASS",raw_sha256=hashlib.sha256(buf).hexdigest(),source_sha256=sorted({f["source_sha256"] for f in data["fixtures"]}),metrics=audit(data))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
