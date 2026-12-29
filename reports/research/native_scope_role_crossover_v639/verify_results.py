"""Actual native content+EOS paired reversal audit at fixed owner and weights."""
import collections,importlib.util,json
from pathlib import Path
base=Path(__file__).resolve().parent
prior=base.parent/"native_role_crossover_v633"/"verify_results.py"
spec=importlib.util.spec_from_file_location("v633_verify",prior);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from_original=base.parent/"native_role_crossover_v635"

def summarize(rows,bags):
    result={}
    for cohort in ("scopeA","scopeB","scopeNeg","newB"):
        r=[x for x in rows if x["case_id"].startswith(cohort+"-")]
        entry=dict(total=len(r),correct=sum(x["completed_correct"] for x in r),
                   eventless=sum(x["eventless_decisions"]>0 for x in r),
                   immediate_eos=sum(x["immediate_eos"] for x in r),
                   wrong_nonempty=sum(not x["completed_correct"] and not x["empty"] for x in r))
        if cohort in ("scopeA","scopeB"):
            g=collections.defaultdict(list)
            for x in r:g[x["case_id"].rsplit("-",1)[0]].append(x)
            if any(len(v)!=2 or k not in bags for k,v in g.items()):raise ValueError("unpaired native scope cases")
            matched=[v for k,v in g.items() if bags[k]["equal"]]
            entry.update(all_pairs=len(g),exact_bag_pairs=len(matched),
              both_correct=sum(all(x["completed_correct"] for x in v) for v in matched),
              one_correct=sum(sum(x["completed_correct"] for x in v)==1 for v in matched))
        result[cohort]=entry
    return result

def verify(path):
    d=json.loads(path.read_text());out=module.verify(path)
    if d["status"].startswith("held_A_gate"):return out
    bags=d["scope_bag_audit"]
    for k,v in bags.items():
        if len(v["token_ids"])!=2 or v["equal"]!=(collections.Counter(v["token_ids"][0])==collections.Counter(v["token_ids"][1])):
            raise ValueError("unqualified same-BPE-bag certificate")
    if d["scope_variant_calibration"]["answer_used"] or d["scope_variant_calibration"]["B_filler_used"]:
        raise ValueError("input scope calibration target leak")
    out["paired_scope"]={}
    old_path=from_original/path.name
    old=json.loads(old_path.read_text()) if old_path.exists() else None
    r=d["coupled_arms"]["slab_1"]
    for s in ("B4","mixed"):
        v=r[s];cross=v["role_crossover"]
        if cross.get("variant")!="scoped":raise ValueError("wrong crossover")
        result=dict(original=summarize(v["result"]["B"]["rows"],bags),scoped=summarize(cross["guarded"]["B"]["rows"],bags),
            original_role_counts=v["result"]["B"]["role_resolution_counts"],scoped_role_counts=cross["guarded"]["B"]["role_resolution_counts"])
        if old is not None:
            p=old["coupled_arms"]["slab_1"][s]
            result["V635_W_parity"]=p["final_W_sha256"]==v["final_W_sha256"]
            result["V635_single_B_raw_parity"]=[x for x in p["result"]["B"]["rows"] if x["case_id"].startswith("newB-")]==[x for x in v["result"]["B"]["rows"] if x["case_id"].startswith("newB-")]
        out["paired_scope"][s]=result
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2,ensure_ascii=False))
