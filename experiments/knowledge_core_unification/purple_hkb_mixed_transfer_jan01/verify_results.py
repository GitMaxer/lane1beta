"""Audit final mixed target source selection, cap, exact domain lifecycle."""
from pathlib import Path
import json
from statistics import median
here=Path(__file__).parent
rows=[json.loads(line)for line in(here/"results_final.jsonl").read_text().splitlines()]
total=dict(worlds=0,target_receipts=0,guard_receipts=0,source_receipts=0,near=0,refused=0,negative=0,underpowered=0,best_single=0,fixed_A=0,fixed_B=0,
           global_control_refusals=0,local_controls_refused=0,source_lifecycles=0,target_guard_lifecycles=0,verified_unchanged_handles=0,fact_lifecycle=0)
heaps=[];joint=[];project=[];q=[];work=[];wall=[];read=[];target_heap=[];guard_heap=[];source_heap=[];raw=[]
for d in rows:
    for s in ("source_a","source_b"):
        a=d[s];assert a["axis"]==1 and a["source_receipts"]==8256
        total["source_receipts"]+=a["source_receipts"];source_heap.append(a["source_heap_total"]);raw.append(a["source_raw_total"])
    for r in d["targets"]:
        total["worlds"]+=1;assert (r["target_fit"],r["target_cal"],r["target_guard"])==(64,128,128)
        total["target_receipts"]+=1152;total["guard_receipts"]+=768
        m=r["multi"];assert m["admitted"]and m["heap"]<=4096 and m["joint_heap"]<=8192
        heaps.append(m["heap"]);joint.append(m["joint_heap"]);work.append(m["work"]);wall.append(m["wall_ms"]);read.append(r["actual"]["multi"]["wall_ms"])
        assert not r["object_multi"]["admitted"]and r["object_multi"]["projected"]>4096;project.append(r["object_multi"]["projected"])
        expected={i for i,v in enumerate(r["mapping"])if v in ("A","B")};pre={int(i):p for i,p in m["preselected"].items()}
        assert set(pre)==expected and all(r["mapping"][i]==("A"if p==0 else"B")for i,p in pre.items())
        assert all(not v["ok"]or r["mapping"][int(i)]==("A"if p=="0"else"B")for i,mm in m["fit_cal"].items()for p,v in mm.items())
        if r["underpowered"]:
            assert m["guard"]["0"]["guard"]==8 and not m["guard"]["0"]["active"];expected.remove(0)
        assert set(m["active"])==expected and all(m["guard"][str(i)]["active"]for i in expected)
        q.extend(v["q"]for v in m["guard"].values()if v["active"])
        h=r["actual"]["multi"]["by_type"];n=sum(v["near_exact"]for v in h.values());assert all(v["near_exact"]==v["statuses"].get("hypothesis",0)for v in h.values())
        total["near"]+=n;total["refused"]+=192-n
        neg=sum(sum(h[k]["statuses"].values())for k in ("unrelated","random"));assert h["unrelated"]["near_exact"]==h["random"]["near_exact"]==0
        total["negative"]+=neg;total["underpowered"]+=192-n-neg
        for name,key in (("object_"+r["best_single_before_guard"],"best_single"),("object_A","fixed_A"),("object_B","fixed_B")):
            z=r["actual"][name]["by_type"];assert all(v["near_exact"]==v["statuses"].get("hypothesis",0)for v in z.values())
            total[key]+=sum(v["near_exact"]for v in z.values())
        for name,x in r["global_controls"].items():
            assert x["active"]==0
            assert sum(v["statuses"].get("hypothesis",0)for v in r["global_actual"][name]["by_type"].values())==0
            total["global_control_refusals"]+=192
        for x in r["local_controls"].values():assert not x["guard_active"];total["local_controls_refused"]+=192
        target_heap.append(r["target_memory"]["total_heap"]);guard_heap.append(r["guard_memory"]["total_heap"])
        print(r["seed"],m["active"],m["heap"],"near",n,"best single",r["best_single_before_guard"])
    life=d["lifecycle"];assert life["actual_fact_priority_tombstone"]and life["final_outputs_exact"]
    total["fact_lifecycle"]+=1
    for s in life["source_lifecycles"]:
        assert s["old_stale"]and s["reissued"]and s["exact_all_outputs"]and len(s["dependent"])==len(s["unaffected"])==3
        total["source_lifecycles"]+=1;total["verified_unchanged_handles"]+=len(s["unaffected"])
    for s in life["target_guard_lifecycles"]:
        assert s["old_stale"]and s["other_handles_exact"]and s["all_outputs_exact"]
        total["target_guard_lifecycles"]+=1;total["verified_unchanged_handles"]+=5
print(json.dumps(dict(**total,retained_heap=[min(heaps),max(heaps)],joint_heap_max=max(joint),rejected_object_projected=[min(project),max(project)],
                      max_accepted_guard_q=max(q),local_total_LS=[min(work),max(work)],admission_wall_ms_median=median(wall),held_read_ms_median=median(read),
                      source_heap_per_family=[min(source_heap),max(source_heap)],source_raw_per_family=[min(raw),max(raw)],
                      target_heap_median=median(target_heap),guard_heap_median=median(guard_heap)),indent=2))
