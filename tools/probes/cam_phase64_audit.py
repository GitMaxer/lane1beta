"""Independent actual acquired relation prior metadata and native output audit."""
import argparse,json,math
from pathlib import Path
from ziwago.research.cam_context import FactKey,FactVersion,VersionLedger

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    total={m:dict(plans=0,selected=0,selected_age=0.,native_score_mass=0.,actual_comparisons=0,positive=0,vote_mass=0.,
        consumer_sources=0,no_admissible_context=0,changed_from_native=0,unknown_conflict_admitted=0,observed_candidate_ids=0,observed_over_budget=0,observed_selected_age=0.) for m in ("native","fixed","hazard","hazard_soft","hazard_anchor","observed_native","observed_hazard","observed_hazard_soft")}
    reads=0;supersession_observations=0
    for r in rows:
        recs=[];byid={}
        for d in r["versions"]:
            d=dict(d);eid=d.pop("episode_id");d["key"]=FactKey(**d["key"]);v=FactVersion(**d);recs.append(v);byid[eid]=v
        ledger=VersionLedger(tuple(recs));assert r["stale_rejected"] and r["initial_restored"]
        supersession_observations+=sum(bool(v.supersedes) for v in recs)
        assert len(byid)==r["stored"]
        def verify(g):
            known=g["known"];valid=g["valid"];plans=g["plans"]
            first={};counts={}
            for v in recs:
                if v.acquired_at<=known:
                    first[v.key]=min(v.acquired_at,first.get(v.key,v.acquired_at));counts[v.key.relation]=counts.get(v.key.relation,0)+bool(v.supersedes)
            ex={}
            for k,t in first.items():ex[k.relation]=ex.get(k.relation,0.)+known-t
            hazards={k:(counts[k],v,(.5+counts[k])/(50+v)) for k,v in ex.items()}
            native=plans["native"]["native_scores"];allowed=plans["native"]["allowed"]
            for mode,p in plans.items():
                assert p["native_scores"]==native and p["allowed"]==allowed
                decisions=[ledger.query(FactKey(**k),valid_at=valid,known_at=known) for k in p["keys"]]
                support={v.record_id for v in recs if any(d.status=="known" and v.record_id in d.supporting_records for d in decisions)}
                assert all(byid[i].record_id in support and byid[i].acquired_at<=known for i in allowed)
                for actual,expect in zip(p["decisions"],decisions,strict=True):
                    assert actual[0]==expect.status or (expect.status=="known" and actual[0]=="known_not_resident")
                    if expect.status!="known":assert not actual[1]
                assert p["hazards"]==[[k,*v] for k,v in sorted(hazards.items())]
                weighted=[]
                for i,score in native:
                    age=known-byid[i].acquired_at;rate=0. if mode=="native" else math.log(2)/128 if mode=="fixed" else hazards[byid[i].key.relation][2]
                    w=math.exp(-rate*age)
                    if mode=="hazard_soft":w=.75+.25*w
                    weighted.append([i,score*w,age,w])
                assert p["weighted_scores"]==weighted
                ranked=sorted(weighted,key=lambda r:-r[1])
                if mode=="hazard_anchor" and native:
                    anchor=native[0][0];ranked=[next(z for z in ranked if z[0]==anchor)]+[z for z in ranked if z[0]!=anchor]
                assert p["selected"]==[x[0] for x in ranked[:p["budget"]]]
                assert set(p["selected"])<=set(allowed)
            return plans
        for g in r["graph"]:
            plans=verify(g)
            for mode,p in plans.items():
                out=total[mode];out["plans"]+=1;out["changed_from_native"]+=p["selected"]!=plans["native"]["selected"]
                out["selected"]+=len(p["selected"]);out["selected_age"]+=sum(g["known"]-byid[i].acquired_at for i in p["selected"])
                out["native_score_mass"]+=sum(s for i,s in p["native_scores"] if i in p["selected"])
        actual=set()
        for g in r["language"]:
            actual.add((g["source_id"],g["tick"]));plans=verify(g)
            baseline_observed=[i for v in g["arms"]["observed_native"]["receipts"] if v["kind"]=="language" for i in v["after"]]
            for mode,a in g["arms"].items():
                assert all(x<=g["raw_votes"].get(t,0)+1e-12 for t,x in a["votes"].items())
                receipts=[v for v in a["receipts"] if v["kind"]=="language"]
                ids=[i for v in receipts for i in v["after"]]
                if mode.startswith("observed_"):
                    kind=mode[len("observed_"):];p=plans[kind];hazards={k:rate for k,events,exposure,rate in p["hazards"]}
                    for v in receipts:
                        accepted=v["eligible_scores"];assert v["eligible_after"]==[i for i in v["before"] if i in p["allowed"]]==[i for i,_ in accepted]
                        total[mode]["observed_candidate_ids"]+=len(accepted)
                        total[mode]["observed_over_budget"]+=len(accepted)>p["budget"]
                        weights={}
                        for i,_ in accepted:
                            age=g["known"]-byid[i].acquired_at;rate=0. if kind=="native" else hazards[byid[i].key.relation]
                            w=math.exp(-rate*age)
                            if kind=="hazard_soft":w=.75+.25*w
                            weights[i]=w
                        assert v["relation_weights"]==[[i,weights[i]] for i,_ in accepted]
                        ranked=sorted(accepted,key=lambda z:-max(0.,z[1])*weights[z[0]])
                        keep={i for i,_ in ranked[:p["budget"]]}
                        assert v["after"]==[i for i,_ in accepted if i in keep]
                    total[mode]["changed_from_native"]+=ids!=baseline_observed
                    total[mode]["observed_selected_age"]+=sum(g["known"]-byid[i].acquired_at for i in ids)
                else:assert set(ids)<=set(plans[mode]["selected"])
                out=total[mode];out["actual_comparisons"]+=1;out["positive"]+=bool(a["votes"]);out["vote_mass"]+=sum(a["votes"].values());out["consumer_sources"]+=len(ids);out["no_admissible_context"]+=not ids
        reads+=len(actual)
    return dict(status="AUDITED_NATIVE_ACQUISITION_RELATION_PRIOR",source_sha256=rows[0]["source_sha256"],totals=total,
        actual_matched_life_ticks=reads,supersession_observations=supersession_observations,stale_rejections=len(rows),G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
