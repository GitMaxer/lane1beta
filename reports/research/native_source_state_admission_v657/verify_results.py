"""Recompute source-only admission from actual recorded paired gap receipts."""
import importlib.util,json
from pathlib import Path
import torch
base=Path(__file__).resolve().parent
def load(name,dir):
    spec=importlib.util.spec_from_file_location(name,base.parent/dir/"verify_results.py")
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
v631=load("v631","native_margin_slab_v631")
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission

def verify(path):
    d=json.loads(path.read_text());out=v631.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    r=d["coupled_arms"]["slab_1"];q=r["dynamic_post_AB_protocol"];p=r["state_admission_protocol"]
    if p["heldout_used_for_choice"] or not q["source_only"] or not r["B4_anchor_restored"]:raise ValueError("unqualified state-admission protocol")
    old=json.loads((base.parent/"native_dynamic_state_source_guard_v655"/path.name).read_text())["coupled_arms"]["slab_1"]
    out["V655_shared_parity"]={}
    for s in ("B4","split_AB"):
        a,b=r[s],old[s]
        out["V655_shared_parity"][s]=dict(W=a["final_W_sha256"]==b["final_W_sha256"],raw=all(a["result"][g]["rows"]==v["rows"] for g,v in b["result"].items()),
            scoped=all(a["role_crossover"]["guarded"][g]["rows"]==v["rows"] for g,v in b["role_crossover"]["guarded"].items()),credits=a["local_receipts"]==b["local_receipts"],replay=a["replay"]==b["replay"])
    if not all(all(x.values()) for x in out["V655_shared_parity"].values()):raise ValueError("shared B4/AB historical parity fails")
    pre=r["post_AB_current_trace"];v631.trace(pre,path,q["W_sha"])
    if pre["archive"]["feature_matrix_sha256"]!=old["post_AB_current_trace"]["archive"]["feature_matrix_sha256"]:raise ValueError("current physical source feature parity failure")
    candidates=r["state_admission_candidates"];names=list(candidates)
    if not names or names[0]!="full":raise ValueError("unqualified candidate ordering")
    base_visits=[x["pair_id"] for x in old["U_dynamic"]["replay"][0]["pair_receipts"]]
    accepted=[];attempted_ticks=capture_ticks=attempted_visits=admitted_visits=0;out["candidates"]={}
    current_W=q["W_sha"];current_owner=q["anchor"]
    for k,m in candidates.items():
        z=v631.stage(m,r["blend"],d["vocab_count"])
        if m["result"]:raise ValueError("heldout evaluated before admission")
        if m["pre_W_sha"]!=current_W or m["pre_owner"]!=current_owner or m["pre_trace_sha"]!=pre["archive"]["sha256"] or m["pre_source"]!=q["source"] or m["post_source"]!=q["source"]:
            raise ValueError("attempt owner/source/pretrace mismatch")
        if m["pre_weights"]["projector"]!=m["pre_W_sha"] or m["post_weights"]["projector"]!=m["final_W_sha256"] or max(m["B4_source_floor"].values())>2e-6:
            raise ValueError("candidate projector/source floor mismatch")
        post=m["post_trace"];v631.trace(post,path,m["final_W_sha256"])
        pk=tuple(map(tuple,m["pre_keys"]));tk=tuple(map(tuple,m["post_keys"]))
        if pk!=eventful_keys(pre["receipts"]) or tk!=eventful_keys(post["receipts"]):
            raise ValueError("actual paired source keys mismatch")
        t=lambda x:torch.tensor(x,dtype=torch.float64)
        decision=source_state_admission(pk,t(m["pre_content"]),t(m["pre_role"]),tk,t(m["post_content"]),t(m["post_role"]),eos_token=50256)
        if json.loads(json.dumps(decision))!=m["gate"]:raise ValueError("source gate receipt mismatch")
        visits=[x["pair_id"] for x in m["replay"][0]["pair_receipts"]]
        expected=base_visits if k=="full" else base_visits[:5] if k=="first_half" else base_visits[5:]
        if visits!=expected:raise ValueError("candidate actual lesson order mismatch")
        attempted_visits+=len(visits);attempted_ticks+=z["replay_ticks"];capture_ticks+=post["capture_ticks"]
        if decision["admitted"]:
            if not m.get("admitted_owner_retained"):raise ValueError("missing admitted state receipt")
            accepted.append(k);admitted_visits+=len(visits);pre=post;current_W=m["final_W_sha256"];current_owner=m["post_owner"]
        elif not m.get("rejected_exact_owner_restored"):raise ValueError("missing rejected state rollback")
        out["candidates"][k]=dict(admitted=decision["admitted"],protected=decision["protected"],lost=decision["lost"],
            continuous_floor_content_shortfall=decision["continuous_floor_content_shortfall"],continuous_floor_role_shortfall=decision["continuous_floor_role_shortfall"],
            pre_eventful=decision["pre_eventful"],post_eventful=decision["post_eventful"],replay_ticks=z["replay_ticks"],capture_ticks=post["capture_ticks"],W_sha=m["final_W_sha256"])
    expected_names=["full"] if candidates["full"]["gate"]["admitted"] else ["full","first_half","second_half"] if candidates.get("first_half",{}).get("gate",{}).get("admitted") else ["full","first_half"]
    if names!=expected_names or attempted_visits>p["maximum_attempted_visits"]:raise ValueError("bounded sequential candidate policy mismatch")
    f=r["state_admission_final"];c=f["role_crossover"]
    if f["admitted_candidates"]!=accepted or f["W_sha"]!=current_W or f["owner"]!=current_owner or f["source"]!=q["source"] or not f["AB_anchor_restored"]:
        raise ValueError("final selected source owner mismatch")
    if not c["exact_owner_restored"] or not c["original_raw_parity"] or c["weights"]["projector"]!=current_W or c["source"]!=q["source"]:
        raise ValueError("selected owner crossover mismatch")
    if any(v["rows"]!=c["original_repeat"][g]["rows"] for g,v in f["result"].items()):raise ValueError("final raw repeat mismatch")
    out["full_candidate_V655_parity"]={k:candidates["full"][k]==old["U_dynamic"][k] for k in ("final_W_sha256","local_receipts","replay")}
    if not all(out["full_candidate_V655_parity"].values()):raise ValueError("full candidate historical parity fails")
    if accepted==["full"] or not accepted:
        expected=old["U_dynamic"] if accepted else old["split_AB"]
        if any(f["result"][g]["rows"]!=v["rows"] for g,v in expected["result"].items()):raise ValueError("final known historical diagonal mismatch")
    out["selected"]=dict(candidates=accepted,attempted_visits=attempted_visits,admitted_visits=admitted_visits,replay_ticks=attempted_ticks,post_candidate_capture_ticks=capture_ticks,
                        original=v631.outcome(f["result"]),scoped=v631.outcome(c["guarded"]))
    return out
if __name__=="__main__":print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
