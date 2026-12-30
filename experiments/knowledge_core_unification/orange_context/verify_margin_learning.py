#!/usr/bin/env python3
"""Independent native margin-cycle receipts and strict free response scoring."""
import argparse,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256


def need(ok,msg):
    if not ok:raise ValueError(msg)

def verify(p):
    d=json.loads(p.read_text());need(d["status"]=="complete"and d["root_restored"]and not d["release_permitted"]and d["vocab_count"]==50257,"incomplete margin run")
    seq=[v for phase in d["schedule"]for v in phase];counts={}
    testinv={r["case"]:r for r in d["tests"]}
    for name,arm in d["arms"].items():
        need(len(arm["steps"])==len(seq)and arm["steps"][0]["before"]["owner"]==d["root_sha"],"unmatched source wave root")
        physical_ticks=0;native_spiking=0;native_dendritic=0;updates=[]
        for i,(index,t)in enumerate(zip(seq,arm["steps"],strict=True)):
            need(t["lesson"]==index and t["status"]=="committed"and t["source_before"]==t["source_after"],"source lesson drift")
            if i:need(arm["steps"][i-1]["after"]["owner"]==t["before"]["owner"],"training owner changed across read-only evaluation")
            inv=d["inventory"][index];p=t["panel"];w=p["writes"][0];native=t["native_wave"]
            need(w["actual_bpe_source"]==inv["source_ids"]and w["trace"]==inv["response_ids"]+[50256]and w["trace_status"]=="unique","native source or teacher trace")
            cr=native["credit"][0]["token_credit_receipts"]
            for m,c in zip(p["mesh"],cr,strict=True):
                need(m["vocab_count"]==50257 and m["frame_ticks"]==list(range(m["before"]+1,m["after"]+1)),"physical credit frame")
                updates.append((c,m))
            native_spiking+=native["spiking"];native_dendritic+=native["dendritic"];physical_ticks+=t["after"]["ticks"]-t["before"]["ticks"]
        records=arm["credits"];need(len(records)==len(updates),"missing actual credit")
        scored=0;nonzero=0;prepositive=0;postpositive=0;lost=0;zero_guard=0;applied_norm=0.;budget=0.;changed=0;content_positive=0;stop_positive=0
        for r,(native,mesh)in zip(records,updates,strict=True):
            need(r["target"]==native["target_token_id"]and r["ticks"]==mesh["frame_ticks"]and r["native_updated"]==native["mesh_event_available"],"teacher role or physical time mismatch")
            if not r["native_updated"]:
                need(r["local"]is None,"eventless credit write");continue
            local=r["local"];need(local and data_sha256(torch.tensor(local["feature"],dtype=torch.float32))==local["feature_sha"],"actual read geometry")
            need(local["previous_rows"]==scored and local["target"]==r["target"],"history lineage")
            scored+=1;norm=local["applied_norm"];b=local["certificate"]["stock_budget"]
            need(math.isfinite(norm)and norm>=0 and norm<=b+1e-4,"native budget breach")
            if name=="guarded_waterfill":
                need(local["previous_positive"]==local["previous_positive_retained"],"guard lost protected current margin")
                zero_guard+=local["certificate"]["alpha"]<=1e-9
            nonzero+=norm>1e-8;prepositive+=local["pre_margin"]>0;postpositive+=local["post_margin"]>0
            content_positive+=r["target"]!=50256 and local["post_margin"]>0
            stop_positive+=r["target"]==50256 and local["post_margin"]>0
            lost+=local["previous_positive"]-local["previous_positive_retained"];applied_norm+=norm;budget+=b
            if local["changed_columns"]is not None:changed+=local["changed_columns"]
        need(scored==native_spiking,"actual native credit accounting")
        phases={}
        for phase,results in arm["phases"].items():
            counts2=dict(known_exact=0,known_cases=0,held_exact=0,held_cases=0,unknown_cases=0,early_eos=0,eventless=0,free_ticks=0,known_old_correct=0,known_first_cue=0,known_first_eventful=0,known_wrong_with_first_cue_and_eventful=0,records=[])
            for case,r in results.items():
                target=testinv[case]["expected"];actual=r["output"];finish=r["finish_reason"]
                correct=target is not None and actual==target and finish=="learned_eos"and all(m["eventful"]for m in r["mesh"])
                need(correct==r["correct"]and r["source_status"]==testinv[case]["source_status"],"strict free scoring/source")
                if target is None:need(all(m["ca3_row"] is None for m in r["mesh"]),"unknown trace fallback");counts2["unknown_cases"]+=1
                elif case.startswith("K"):counts2["known_cases"]+=1;counts2["known_exact"]+=correct
                else:counts2["held_cases"]+=1;counts2["held_exact"]+=correct
                counts2["known_old_correct"]+=bool(target is not None and int(case[1:])<2 and correct)
                first=r["mesh"][0]if r["mesh"]else {}
                if target is not None:
                    cue=first.get("ca3_trace_status")=="unique"and first.get("ca3_cue_available",False)
                    ev=bool(first.get("eventful",False));counts2["known_first_cue"]+=bool(cue);counts2["known_first_eventful"]+=ev
                    counts2["known_wrong_with_first_cue_and_eventful"]+=bool(cue and ev and not correct)
                counts2["early_eos"]+=finish=="learned_eos"and actual==""
                counts2["eventless"]+=sum(not m["eventful"]for m in r["mesh"]);counts2["free_ticks"]+=r["physical_ticks"]
                counts2["records"].append(dict(case=case,expected=target,output=actual,finish=finish,correct=correct))
            phases[phase]=counts2
        counts[name]=dict(physical_training_ticks=physical_ticks,spiking=native_spiking,dendritic=native_dendritic,nonzero_projector_writes=nonzero,
                          teacher_pre_positive=prepositive,teacher_post_positive=postpositive,teacher_content_post_positive=content_positive,teacher_stop_post_positive=stop_positive,
                          previous_positive_losses=lost,zero_guard=zero_guard,stock_budget=budget,applied_norm=applied_norm,measured_sparse_column_writes=changed if name!="stock"else None,phases=phases)
    return dict(seed=d["seed"],arms=counts)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("paths",type=Path,nargs="+");a=p.parse_args()
    print(json.dumps([verify(p) for p in a.paths],indent=2,ensure_ascii=False))
