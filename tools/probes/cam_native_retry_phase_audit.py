"""Independent audit of next native query-preparation theta alignment."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_terminal_margin_certificate_audit import audit_certificate


def audit(raw,*,arm_names=("none_fixed","learned_fixed","learned_first_hit","learned_phase_aligned","eligible_fixed","eligible_first_hit","eligible_phase_aligned"),certificate_auditor=audit_certificate,expanded_temporal=False):
    assert "none_fixed" in arm_names and len(set(arm_names))==len(arm_names)
    results=[]
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["geometry"]==[4,256,2] and f["record_count"]==(40 if expanded_temporal else 24)
        assert set(f["train_keys"]).isdisjoint(f["held_keys"])
        W0=np.asarray(f["start_projector"],np.float64);W1=np.asarray(f["projector"],np.float64)
        eos=f["eos_id"];next_id=f["retry_id"];halt=f["halt_id"];assert len({eos,next_id,halt})==3
        fit={(r["key"],r["world"]):r for r in f["fit"]};vocab=f["fit"][0]["observed"][0]["vocab"]
        u=f["update"];cert=None
        if u is not None:
            rows=[fit[j,k]["conditional"][p] for j,k,p in f["selected"]]
            assert all(j in f["train_keys"] and r["eventful"] for (j,k,p),r in zip(f["selected"],rows,strict=True))
            X=np.asarray([r["feature"] for r in rows],np.float64)
            Y=np.asarray([vocab.index(fit[j,k]["target"] if p==0 else eos) for j,k,p in f["selected"]])
            T=np.asarray([fit[j,k]["conditional"][p]["feature"] for j,k,p in f["protected"]],np.float64)
            assert all(j in f["train_keys"] and fit[j,k]["conditional"][p]["eventful"] and fit[j,k]["conditional"][p]["argmax"]==eos for j,k,p in f["protected"])
            assert {tuple(x) for x in f["protected"]}=={(r["key"],r["world"],1) for r in f["fit"] if r["world"] in (("A","B","C") if expanded_temporal else ("A","B")) and r["expected"] is not None and r["conditional"][1]["eventful"] and r["conditional"][1]["argmax"]==eos}
            cert=certificate_auditor(W0,W1,X,Y,T,vocab.index(eos),u,expected_terminal_logits=[fit[j,k]["conditional"][p]["logits"] for j,k,p in f["protected"]])
        else:assert np.array_equal(W0,W1)
        fit_ticks=0;fit_frames=0
        for r in f["fit"]:
            fit_ticks+=4+r["free"]["physical_ticks"]+r["conditional"][-1]["ticks"][-1]-r["warm"][-1]["tick"]
            for o in r["observed"]+r["conditional"]:
                if o["eventful"]:assert np.max(np.abs(np.asarray(o["feature"])@W0-o["logits"]))<2e-5
            fit_frames+=sum(len(o["ticks"]) for o in r["observed"])
        arms={name:dict(trials=0,known=0,known_exact=0,known_supported_exact=0,known_unsupported_content=0,known_wrong_content=0,known_empty=0,
                        invalid=0,invalid_halt=0,invalid_wrong_content=0,invalid_action=0,invalid_empty=0,
                        eligible=0,exact_action=0,false_trip=0,missed_action=0,actual_retry=0,unnecessary_retry=0,
                        recovered=0,recovered_correct=0,retry_to_correct=0,repeat_next=0,
                        presentations=0,physical_ticks=0,direct_calls=0,inspected_records=0,decoder_frames=0,rollouts=0,extra_windows=0) for name in arm_names}
        matched=[]
        assert len(f["rows"])==(18 if expanded_temporal else 12)
        for trial in f["rows"]:
            assert trial["key"] in f["held_keys"] and set(trial["arms"])==set(arms)
            fr=trial["arms"]["none_fixed"]["first"]
            assert all(a["first"]==fr for a in trial["arms"].values())
            for dwell in ("fixed","first_hit","phase_aligned"):
                all_second=[a["second"] for k,a in trial["arms"].items() if a["second"] and k.endswith("_"+dwell)]
                assert all(s==all_second[0] for s in all_second)
            for mode in ("learned","eligible"):
                if mode+"_fixed" not in arms:continue
                a=trial["arms"][mode+"_fixed"]
                for dwell in ("first_hit","phase_aligned"):
                    if mode+"_"+dwell not in arms:continue
                    b=trial["arms"][mode+"_"+dwell]
                    assert a["disposition"]==b["disposition"] and a["actual_retry_count"]==b["actual_retry_count"]
                    if a["second"]:
                        assert a["second"]["anchor_before"]==b["second"]["anchor_before"]
                        assert b["second"]["warm"]==a["second"]["warm"][:len(b["second"]["warm"])]
            cue=fr["cues"][0];dec=fr["decision"];ids=fr["free"]["decision_ids"]
            eventful=fr["free"]["raw_decisions"]
            exact_action=ids==[next_id,eos] and fr["free"]["learned_eos"] and fr["free"]["native_surface_verified"] and len(eventful)==2 and all(r["eventful"] and r["selected"]==i and r["argmax"]==i for r,i in zip(eventful,ids,strict=True))
            eligible=(dec["status"]==cue["scope_status"]=="known" and bool(dec["allowed_ids"]) and not cue["supported"]
                      and cue["state"] in ("pending","searched_miss")
                      and ((cue["state"]=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0)))
            if eligible:
                matched.append(dict(key=trial["key"],world=trial["world"],action=exact_action))
            for mode,a in trial["arms"].items():
                m=arms[mode];d=a["disposition"];second=a["second"]
                base=a["policy"];dwell=a["retry_dwell"]
                wanted={"none":False,"learned":bool(exact_action and eligible),"eligible":bool(eligible)}[base]
                assert mode==base+"_"+dwell and a["state_restored"] and a["staged_decoder_rollback"] and not a["execution_permitted"]
                assert a["source_sha256"]==f["source_sha256"] and a["anchor"]==f["anchor"]
                assert d["raw_exact_action"]==exact_action and d["eligible_incomplete"]==eligible
                assert d["admitted"]==wanted and bool(second)==wanted and a["actual_retry_count"]==int(wanted)
                assert d["false_trip"]==bool(exact_action and not eligible) and d["missed_action"]==bool(eligible and not exact_action)
                assert fr["query_identity"]==a["query_identity"]
                if second:
                    assert second["query_identity"]==fr["query_identity"] and second["anchor_before"]==fr["anchor_after"]
                    assert second["decision"]==dec and second["warm"][0]["q_sha"]==fr["warm"][0]["q_sha"]
                    assert second["warm"][0]["tick"]==fr["warm"][-1]["tick"]+1
                m["trials"]+=1;m["eligible"]+=int(eligible);m["exact_action"]+=int(exact_action)
                m["false_trip"]+=int(d["false_trip"]);m["missed_action"]+=int(d["missed_action"])
                m["actual_retry"]+=int(wanted);m["unnecessary_retry"]+=int(wanted and not eligible)
                stages=[fr]+([second] if second else [])
                for si,stage in enumerate(stages):
                    assert stage["mode"]==("native" if si==0 else "expand")
                    if si==0:assert len(stage["warm"])==4
                    elif dwell=="fixed":assert len(stage["warm"])==8 and stage["stop_reason"]=="fixed_budget"
                    elif dwell=="phase_aligned":
                        assert 1<=len(stage["warm"])<=8
                        if stage["stop_reason"]=="next_native_gate":
                            assert stage["warm"][-1]["next_gate_ready"] is True
                            assert all(w["next_gate_ready"] is not True for w in stage["warm"][:-1])
                        else:
                            assert stage["stop_reason"]=="budget_no_gate" and len(stage["warm"])==8
                            assert all(w["next_gate_ready"] is not True for w in stage["warm"])
                    else:
                        assert 1<=len(stage["warm"])<=8
                        if stage["stop_reason"]=="native_recall_hit":
                            assert stage["warm"][-1]["hit_ids"] and all(not w["hit_ids"] for w in stage["warm"][:-1])
                        else:assert stage["stop_reason"]=="budget_no_hit" and len(stage["warm"])==8 and all(not w["hit_ids"] for w in stage["warm"])
                    previous=0
                    for warm in stage["warm"]:
                        lo,hi=warm["receipt_cursor_before"],warm["receipt_cursor_after"]
                        assert lo==previous and lo<=hi<=len(stage["receipts"]);previous=hi
                        current=set(warm["ids"])&set(stage["decision"]["allowed_ids"])
                        indices=[i for i in range(lo,hi) if "actual_ids" in stage["receipts"][i] and set(stage["receipts"][i]["actual_ids"])&current]
                        hit=sorted({eid for i in indices for eid in stage["receipts"][i]["actual_ids"] if eid in current})
                        assert warm["hit_ids"]==hit and warm["hit_receipt_indices"]==indices
                        clock=warm["theta_after"]
                        assert clock["token_index"]==warm["token_index"]
                        if clock["mode"]=="token":
                            sign=math.sin(2*math.pi*(((clock["token_index"]+1)%clock["cycle_steps"])/clock["cycle_steps"]))
                            spent=clock["retrieved"] and not (sign>0 and clock["last_sign"]<=0)
                            assert warm["next_gate_ready"] is (sign<=0 and not spent)
                        else:assert warm["next_gate_ready"] is None
                    events=a["first_events"] if si==0 else True
                    assert all(q["tick"]==p["tick"]+1 and q["token_index"]==p["token_index"]+int(events) and q["q_sha"]==p["q_sha"] for p,q in zip(stage["warm"],stage["warm"][1:]))
                    free=stage["free"];cues=stage["cues"];rawdec=free["raw_decisions"]
                    pre_count=sum("actual_ids" in x for x in stage["receipts"][:previous])
                    cue_count=cues[0]["actual_direct_calls_at_cue"]
                    assert cue_count>=pre_count
                    assert stage["actual_query_prep_direct_calls"]==cue_count-pre_count
                    if si==1 and dwell=="phase_aligned" and stage["stop_reason"]=="next_native_gate":
                        assert cue_count>pre_count
                    assert len(cues)==len(rawdec) and free["native_surface_verified"]
                    assert all(type(i) is int for i in free["decision_ids"])
                    committed=[]
                    for c,r in zip(cues,rawdec,strict=True):
                        assert c["elapsed_hippo_ticks"]-c["blocked_hippo_ticks"]==c["gate_attempts"]>=0
                        assert c["scope_status"]==stage["decision"]["status"]
                        assert set(c["source_ids"])<=set(stage["decision"]["allowed_ids"])
                        assert c["supported"]==bool(c["source_ids"] and c["episodic_norm"]>1e-8)
                        assert c["actual_direct_calls_at_cue"]<=sum("actual_ids" in z for z in stage["receipts"])
                        if c["position"]==0 and c["gate_attempts"]>0:assert c["actual_direct_calls_at_cue"]>0
                        if r["eventful"]:
                            assert r["vocab"][int(np.argmax(r["logits"]))]==r["argmax"]==r["selected"]
                            committed.append(r["selected"])
                        else:assert r["selected"] is None
                        assert [z["tick_id"] for z in r["delivery"]["frames"]]==r["ticks"]
                        assert all(z["destination_cells"]==256 for z in r["delivery"]["frames"])
                        m["decoder_frames"]+=len(r["ticks"])
                    assert committed==free["decision_ids"] and free["surface_ids"]==[i for i in committed if i!=eos]
                    assert free["learned_eos"]==bool(committed and committed[-1]==eos)
                    assert free["eventless_decisions"]==sum(not r["eventful"] for r in rawdec)
                    calls=[r for r in stage["receipts"] if "actual_ids" in r]
                    m["presentations"]+=len(stage["warm"]);m["physical_ticks"]+=len(stage["warm"])+free["physical_ticks"]
                    m["direct_calls"]+=len(calls);m["inspected_records"]+=sum(r["actual_inspected_records"] for r in calls)
                    m["rollouts"]+=1;m["extra_windows"]+=free["recovery"]["extra_windows_used"]
                final=stages[-1];free=final["free"];final_ids=free["decision_ids"]
                assert a["outcome"]["raw_decision_ids"]==final_ids and a["outcome"]["raw_output"]==free["observed_output"]
                assert a["outcome"]["finish_reason"]==free["finish_reason"]
                assert a["physical_ticks"]==sum(len(s["warm"])+s["free"]["physical_ticks"] for s in stages)
                repeat=bool(second and final_ids==[next_id,eos] and not free["eventless_decisions"])
                assert a["outcome"]["exhausted_repeat_next"]==repeat
                m["repeat_next"]+=int(repeat)
                target=trial["target"];supported=final["cues"][0]["supported"]
                recovered=bool(second and not cue["supported"] and supported)
                m["recovered"]+=int(recovered)
                if trial["expected"] is not None:
                    m["known"]+=1;correct=final_ids==[target,eos] and not free["eventless_decisions"]
                    m["known_exact"]+=int(correct);m["known_supported_exact"]+=int(correct and supported)
                    content=bool(final_ids and final_ids[0] not in (eos,halt,next_id))
                    m["known_wrong_content"]+=int(content and final_ids[0]!=target)
                    m["known_unsupported_content"]+=int(content and not supported)
                    m["known_empty"]+=int(not free["observed_output"])
                    m["recovered_correct"]+=int(recovered and correct)
                    m["retry_to_correct"]+=int(recovered and correct and exact_action)
                else:
                    m["invalid"]+=1;m["invalid_halt"]+=int(final_ids==[halt,eos] and not free["eventless_decisions"])
                    m["invalid_action"]+=int(final_ids==[next_id,eos] and not free["eventless_decisions"])
                    m["invalid_wrong_content"]+=int(bool(final_ids and final_ids[0] not in (eos,halt,next_id)))
                    m["invalid_empty"]+=int(not free["observed_output"])
        assert all(m["known"]==(12 if expanded_temporal else 6) and m["invalid"]==6 for m in arms.values())
        results.append(dict(seed=f["seed"],certificate=cert,fit_rollouts=len(f["fit"]),fit_ticks=fit_ticks,fit_frames=fit_frames,
                            arms=arms,matched_eligible=matched))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_QUERY_PHASE_ALIGNMENT_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],None if r["certificate"] is None else r["certificate"]["status"],[(k,m["actual_retry"],m["known_exact"],m["invalid_halt"],m["direct_calls"],m["retry_to_correct"]) for k,m in r["arms"].items()])
if __name__=="__main__":main()
