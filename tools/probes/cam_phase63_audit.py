"""Audit strict actual observed prefix closure with no added native votes."""
import argparse,json,itertools,math
from pathlib import Path
from tools.probes.cam_phase55_audit import audit as previous,unclosed

def audit(rows):
    baseline=previous(rows)
    total=dict(actual_comparisons=0,strict_positive=0,planned_positive=0,naive_positive=0,strict_unclosed=0,planned_unclosed=0,
        withheld_actual_nodes=0,graph_root_source_positive=0,graph_mid_source_positive=0,root_comparisons=0,mid_comparisons=0,
        planned_observed_ids=0,strict_retained_ids=0,planned_empty=0,strict_empty=0,new_empty=0,
        planned_positive_sources=0,strict_positive_sources=0,planned_vote_mass=0.,strict_vote_mass=0.,naive_vote_mass=0.,
        replanned_positive=0,replanned_unclosed=0,replanned_ids=0,replanned_empty=0,replanned_positive_sources=0,
        replanned_vote_mass=0.,strict_observed_score=0.,replanned_observed_score=0.,replanned_root_positive=0,replanned_mid_positive=0,naive_observed_ids=0,naive_empty=0,replanned_eligible_ids=0,replanned_eligible_empty=0,raw_observed_ids=0,raw_empty=0)
    for r in rows:
        roots={p[0] for g in r["graph"] for p in g["plan"]["paths"]}
        for g in r["language"]:
            plan=g["plan"];req={i:tuple(path[:k]) for path in plan["paths"] for k,i in enumerate(path)}
            assert all(v<=g["closed_votes"].get(t,0)+1e-12 for t,v in g["strict_votes"].items())
            total["actual_comparisons"]+=1;total["strict_positive"]+=bool(g["strict_votes"]);total["planned_positive"]+=bool(g["closed_votes"]);total["naive_positive"]+=bool(g["naive_votes"])
            assert all(v<=g["raw_votes"].get(t,0)+1e-12 for t,v in g["replanned_votes"].items())
            total["replanned_positive"]+=bool(g["replanned_votes"]);total["replanned_vote_mass"]+=sum(g["replanned_votes"].values())
            total["replanned_root_positive" if g["seed_id"] in roots else "replanned_mid_positive"]+=bool(g["replanned_votes"])

            if g["seed_id"] in roots:
                total["graph_root_source_positive"]+=bool(g["strict_votes"]);total["root_comparisons"]+=1
            else:
                total["graph_mid_source_positive"]+=bool(g["strict_votes"]);total["mid_comparisons"]+=1
            total["planned_vote_mass"]+=sum(g["closed_votes"].values());total["strict_vote_mass"]+=sum(g["strict_votes"].values());total["naive_vote_mass"]+=sum(g["naive_votes"].values())
            old=[x["dht_episode_id"] for x in g["closed_diagnostics"]["episode_comparisons"] if x.get("status")=="positive"]
            new=[x["dht_episode_id"] for x in g["strict_diagnostics"]["episode_comparisons"] if x.get("status")=="positive"]
            assert set(new)<=set(old)
            total["planned_positive_sources"]+=len(old);total["strict_positive_sources"]+=len(new)
            pids=[i for v in g["closed_receipts"] if v["kind"]=="language" for i in v["after"]]
            sids=[i for v in g["strict_receipts"] if v["kind"]=="language" for i in v["after"]]
            total["planned_observed_ids"]+=len(pids);total["strict_retained_ids"]+=len(sids)
            total["planned_empty"]+=not pids;total["strict_empty"]+=not sids;total["new_empty"]+=bool(pids) and not sids
            assert set(new)<=set(sids)
            rp=[i for v in g["replanned_receipts"] if v["kind"]=="language" for i in v["after"]]
            raw_ids=[i for v in g["replanned_receipts"] if v["kind"]=="language" for i in v["before"]]
            eligible_ids=[i for v in g["replanned_receipts"] if v["kind"]=="language" for i in v["eligible_after"]]
            naive_ids=[i for v in g["naive_receipts"] if v["kind"]=="language" for i in v["after"]]
            total["raw_observed_ids"]+=len(raw_ids);total["raw_empty"]+=not raw_ids
            total["replanned_eligible_ids"]+=len(eligible_ids);total["replanned_eligible_empty"]+=not eligible_ids
            total["naive_observed_ids"]+=len(naive_ids);total["naive_empty"]+=not naive_ids

            positive_sources=[x["dht_episode_id"] for x in g["replanned_diagnostics"]["episode_comparisons"] if x.get("status")=="positive"]
            assert set(positive_sources)<=set(rp)
            total["replanned_ids"]+=len(rp);total["replanned_empty"]+=not rp;total["replanned_positive_sources"]+=len(positive_sources)
            for original,replanned,strict in zip(g["closed_receipts"],g["replanned_receipts"],g["strict_receipts"],strict=True):
                if original["kind"]!="language":continue
                assert replanned["kind"]=="language" and replanned["before"]==original["before"]
                assert replanned["eligible_after"]==[i for i in original["before"] if i in plan["allowed_ids"]]
                scores={i:max(0.,v) for i,v in replanned["eligible_scores"]};seen=set(scores)
                assert seen==set(replanned["eligible_after"])
                # Independent exact enumeration of only truly observed
                # contiguous prefixes, under the same plan budget.
                choices=[]
                for path in plan["paths"]:
                    prefix=[];sub=[()]
                    for i in path:
                        if i not in seen:break
                        prefix.append(i);sub.append(tuple(prefix))
                    choices.append(sub)
                best=max(sum(scores[i] for option in pick for i in option) for pick in itertools.product(*choices) if sum(map(len,pick))<=plan["budget"])
                selected=replanned["after"];assert set(selected)<=seen and len(selected)<=plan["budget"]
                val=sum(scores[i] for i in selected);strict_val=sum(scores[i] for i in strict["after"])
                assert math.isclose(best,val,abs_tol=1e-12,rel_tol=0.) and math.isclose(val,replanned["observed_objective"],abs_tol=1e-12,rel_tol=0.)
                assert val+1e-12>=strict_val
                total["replanned_unclosed"]+=unclosed(plan["paths"],selected)
                total["strict_observed_score"]+=strict_val;total["replanned_observed_score"]+=val

            for p,s in zip(g["closed_receipts"],g["strict_receipts"],strict=True):
                if p["kind"]!="language":continue
                assert s["kind"]=="language" and p["before"]==s["before"] and p["after"]==s["planned_after"]
                seen=set(p["after"])
                expected=[i for i in p["after"] if set(req[i])<=seen]
                missing=[[i,[j for j in req[i] if j not in seen]] for i in p["after"] if not set(req[i])<=seen]
                assert s["after"]==expected and s["missing_predecessors"]==missing
                total["strict_unclosed"]+=unclosed(plan["paths"],s["after"]);total["planned_unclosed"]+=unclosed(plan["paths"],p["after"])
                total["withheld_actual_nodes"]+=len(missing)
    assert total["strict_unclosed"]==total["replanned_unclosed"]==0
    assert total["planned_observed_ids"]-total["strict_retained_ids"]==total["withheld_actual_nodes"]
    assert total["strict_vote_mass"]<=total["planned_vote_mass"]+1e-12
    return dict(status="AUDITED_NATIVE_EXACT_OBSERVED_PREFIX_GUARD",source_sha256=rows[0]["source_sha256"],base=baseline,totals=total,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res["totals"],indent=2))
if __name__=="__main__":main()
