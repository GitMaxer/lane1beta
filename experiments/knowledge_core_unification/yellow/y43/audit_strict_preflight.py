"""Audit exact strict preflight stop triggered by actual missing STOP scores."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
def audit(path):
    H=hashlib.sha256();hist=defaultdict(set);credits=defaultdict(list);risk=None;phases=[];start=None;terminal=None;writes=[]
    for l in path.open("rb"):
        H.update(l);r=json.loads(l)
        if r["stage"]=="start":start=r
        elif r["stage"]=="margin_guard":hist[r["lesson_id"].split("-",2)[2]].add(r["role"])
        elif r["stage"]=="native_pair_credit":credits[r["lesson_id"].split("-",2)[2]].append((r["wave"],[(x["target_position"],x["loss_status"])for x in r["actual"]]))
        elif r["stage"]=="relation_ca3_write":writes.append(r)
        elif r["stage"]=="risk_snapshot":risk=r
        elif r["stage"]=="phase_result":phases.append(r)
        elif r["stage"]=="terminal":terminal=r
    assert start["seed"]==terminal["seed"]==3761 and start["arm"]==terminal["arm"]in ("benefit_old","risk_old","random_old")and terminal["status"]=="FAIL"and terminal["error"]=="all actual qualified training probes and positions"
    phase=4 if start["arm"]=="random_old"else 3;expected=18*phase
    assert risk["phase"]==phase and risk["source_count"]==len(risk["risk"])==len(hist)==expected and set(hist)==set(risk["risk"])
    assert len({w["row"]for w in writes})==expected and len(writes)==54*phase+12*(phase-2)
    missing={s:v for s,v in hist.items()if v!={"ONSET","STOP"}};assert len(missing)==(2 if phase==4 else 1)
    for s,roles in missing.items():
        assert roles=={"ONSET"}and int(s.split("-")[1])>=2*(phase-1)
        assert len(credits[s])==3 and all(all(status=="eventless"for pos,status in pair if pos==1)for _,pair in credits[s])
    assert [r["phase"]for r in phases]==list(range(1,phase))
    return dict(status="INDEPENDENT_Y43_STRICT_PREFLIGHT_STOP_VERIFIED",seed=start["seed"],arm=start["arm"],actual_acquisitions=len(writes),actual_current_source_rows=expected,actual_scored_ONSET_probes=len(hist),missing_STOP={s:credits[s]for s in missing},phase2_pre=phases[1]["pre_exact"],phase2_post=phases[1]["post_exact"],last_completed_phase=phases[-1]["phase"],last_phase_pre=phases[-1]["pre_exact"],last_phase_post=phases[-1]["post_exact"],raw_bytes=path.stat().st_size,raw_sha256=H.hexdigest(),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[audit(x)for x in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(res,sort_keys=True))
if __name__=="__main__":main()
