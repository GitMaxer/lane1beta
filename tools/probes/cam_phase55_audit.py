"""Brute-force exact prefix closure auditor on actual native graph relevance."""
import argparse,itertools,json,math
from pathlib import Path

def verify(p,naive=None):
    paths=p["paths"];allow=set(p["allowed_ids"]);score=dict(p["native_scores"]);selected=set(p["selected"])
    assert selected<=allow and len(selected)<=p["budget"] and set(score)<=allow
    blocked=set();choices=[]
    for path in paths:
        pre=[()];prefix=[];cut=False
        for i in path:
            if i not in allow:cut=True
            if cut:blocked.add(i);continue
            prefix.append(i);pre.append(tuple(prefix))
        choices.append(pre)
        for j,i in enumerate(path):
            if i in selected:assert set(path[:j])<=selected
    assert blocked==set(p["blocked"])
    best=0.
    for pick in itertools.product(*choices):
        ids=[i for option in pick for i in option]
        if len(ids)<=p["budget"]:best=max(best,sum(score.get(i,0.) for i in ids))
    assert math.isclose(best,p["objective"],abs_tol=1e-12,rel_tol=0.)
    assert math.isclose(sum(score.get(i,0.) for i in selected),best,abs_tol=1e-12,rel_tol=0.)
    if naive is None:return
    assert naive==[i for i,s in p["native_scores"][:p["budget"]]]
    lacks=sum(i in naive and any(j not in naive for j in path[:k]) for path in paths for k,i in enumerate(path))
    return lacks,sum(score.get(i,0.) for i in naive),best

def unclosed(paths,ids):
    ids=set(ids)
    return sum(i in ids and not set(path[:k])<=ids for path in paths for k,i in enumerate(path))

def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    totals=dict(records=0,training_ticks=0,actual_graph_queries=0,naive_unclosed_nodes=0,naive_incomplete_plans=0,closed_score=0.,naive_score=0.,
        physical_read_ticks=0,consumer_comparisons=0,closed_positive=0,naive_positive=0,evictions=0,
        native_closed_return_unclosed=0,native_naive_return_unclosed=0,closed_consumer_unclosed=0,naive_consumer_unclosed=0)
    for r in rows:
        totals["records"]+=r["stored"];totals["training_ticks"]+=r["actual_training_ticks"];assert len(r["edges"])==12
        for g in r["graph"]:
            p=g["plan"];allowed={i for d in g["decision"] for i in d["allowed_ids"]}
            assert set(p["allowed_ids"])<=allowed
            n,ns,cs=verify(p,g["naive"]);totals["naive_unclosed_nodes"]+=n;totals["naive_incomplete_plans"]+=bool(n)
            totals["closed_score"]+=cs;totals["naive_score"]+=ns;totals["actual_graph_queries"]+=2
            assert set(g["native_closed"]["ranked_episode_ids"])<=set(p["selected"])
            assert set(g["native_naive"]["ranked_episode_ids"])<=set(g["naive"])
            totals["native_closed_return_unclosed"]+=unclosed(p["paths"],g["native_closed"]["ranked_episode_ids"])
            totals["native_naive_return_unclosed"]+=unclosed(p["paths"],g["native_naive"]["ranked_episode_ids"])
        ticks=set()
        for g in r["language"]:
            ticks.add((g["seed_id"],g["tick"]));p=g["plan"]
            for votes in (g["closed_votes"],g["naive_votes"]):
                assert all(v<=g["raw_votes"].get(t,0)+1e-12 for t,v in votes.items())
            for key,allowed in (("closed_receipts",p["selected"]),("naive_receipts",g["naive"])):
                assert all(set(v["after"])<=set(allowed) for v in g[key] if v["kind"]=="language")
                totals["closed_consumer_unclosed" if key=="closed_receipts" else "naive_consumer_unclosed"]+=sum(unclosed(p["paths"],v["after"]) for v in g[key] if v["kind"]=="language")
            totals["closed_positive"]+=bool(g["closed_votes"]);totals["naive_positive"]+=bool(g["naive_votes"]);totals["consumer_comparisons"]+=1
        totals["physical_read_ticks"]+=len(ticks)
        e=r["eviction"];p=e["plan"];verify(p)
        assert e["stale_rejected"] and e["root"] in p["blocked"] and e["child"] in p["blocked"] and e["child"] not in p["selected"]
        totals["evictions"]+=1
    return dict(status="AUDITED_NATIVE_EXACT_CONTEXT_CLOSURE",source_sha256=rows[0]["source_sha256"],totals=totals,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
