"""Audit local native receipts; publish aggregate counts only."""
import argparse,json
from pathlib import Path
MODES=("stock","first_only","cap1")
ARMS=MODES+("all_cap1",)
def check_call(c):
    groups=c["groups"];reads=c["reads"]
    assert c["mode"] in MODES and len(groups)==len(reads) and groups
    assert len(c["decisions"])<=2 and len(reads)<=2
    assert all(1<=len(g)<=(2 if c["mode"]=="cap1" else 1) for g in groups)
    assert all(w["ticks"]==len(w["frames"])>0 for g in groups for w in g)
    assert all(g[0]["onset"] and all(not w["onset"] for w in g[1:]) for g in groups)
    assert all(not w["event"] for g in groups for w in g[:-1])
    assert c["ticks"]==len(c["outside"])+sum(w["ticks"]for g in groups for w in g)
    assert c["extra"]==sum(len(g)-1 for g in groups)
    assert c["extra_ticks"]==sum(w["ticks"]for g in groups for w in g[1:])
    for g,r in zip(groups,reads):
        assert len(r["frames"])==sum(w["ticks"]for w in g)
        assert r["vocab"]==50257
    if c["exact"]:assert c["first"] and c["eventful"] and c["eos"]
def comparison(a,b):
    # First onset starts from exact same owner. Continuations are comparable
    # only if earlier physical window frames and committed prefix agree.
    assert a["key"]==b["key"]and a["before"]==b["before"]
    out=dict(eligible=0,frame_equal=0,tick_equal=0,event_equal=0,
             eventful_source=0,eventless_source=0,whole_read_equal=0,whole_scores_equal=0,
             onset_eligible=0,onset_frame_equal=0,continuation_eligible=0,continuation_frame_equal=0,
             encoded_equal=0,mixed_equal=0,input_equal=0)
    if a["outside"]!=b["outside"]:return out
    for i,(ga,gb,ra,rb)in enumerate(zip(a["groups"],b["groups"],a["reads"],b["reads"])):
        if ra["prefix"]!=rb["prefix"]:break
        x,y=ga[0],gb[0]
        out["eligible"]+=1
        phase="onset" if i==0 else "continuation"
        out[phase+"_eligible"]+=1
        out[phase+"_frame_equal"]+=x["frames"]==y["frames"]
        out["frame_equal"]+=x["frames"]==y["frames"]
        for k,r in (("encoded_equal","encoded"),("mixed_equal","mixed"),("input_equal","before")):
            out[k]+=ra["capture"][r]==rb["capture"][r]
        out["tick_equal"]+=x["ticks"]==y["ticks"]
        out["event_equal"]+=x["event"]==y["event"]
        out["eventful_source"]+=x["event"]
        out["eventless_source"]+=not x["event"]
        out["whole_read_equal"]+=ra["read"]==rb["read"]
        out["whole_scores_equal"]+=ra["logits"]==rb["logits"]
        if ([w["frames"]for w in ga]!=[w["frames"]for w in gb]
            or ra["read"]!=rb["read"]or ra["logits"]!=rb["logits"]):break
    return out
def aggregate(q):
    return dict(calls=len(q),exact=sum(x["exact"]for x in q),first=sum(x["first"]for x in q),
                eventful=sum(x["eventful"]for x in q),eos=sum(x["eos"]for x in q),
                ticks=sum(x["ticks"]for x in q),outside_ticks=sum(len(x["outside"])for x in q),extra=sum(x["extra"]for x in q),
                extra_ticks=sum(x["extra_ticks"]for x in q),
                max_call_ticks=max(x["ticks"]for x in q),max_extra_ticks=max(x["extra_ticks"]for x in q),
                calls_using_recovery=sum(x["extra"]>0 for x in q))
def summarize(d,p):
    assert d["verified_prior"] and d["seed"]==4103
    assert len(d["lessons"])==32 and d["lessons"]==p["lessons"]
    assert d["B_lessons"]==p["B_lessons"][:4]
    for k,v in d["panels"].items():assert v==p["panels"][k]
    total=d["lessons"]+d["B_lessons"]+sum([q["rows"]for q in d["panels"].values()],[])
    out=dict(status="EXPOSED_RECEIVER_ATTRIBUTION_COMMITTED_TURN",release=False,
             seed=4103,shared_pin="7f2f63349d0a348148ecf42826e6daf2cab6f6e3",
             sll_updates=sum(x["updates"]for x in d["lessons"]+d["B_lessons"]),
             physical_ticks=sum(x["ticks"]for x in total),native_free_calls=sum(len(q["rows"])for q in d["panels"].values()),stages={})
    assert set(d["assays"])=={"A8","B2"}
    for stage,assay in d["assays"].items():
        assert assay["restored"]
        singles=assay["singles"];chains=assay["chains"]
        assert set(singles)==set(MODES) and all(len(q)==6 for q in singles.values())
        assert len({c["before"]for q in singles.values()for c in q})==1
        baseline=d["panels"]["A8" if stage=="A8" else "A_after_B2"]["rows"]
        expected=d["panels"]["B0" if stage=="A8" else "B2"]["rows"]
        for q,z in zip(singles["stock"],baseline+expected):
            assert all(q[k]==z[k]for k in ("key","exact","first","eventful","eos","decisions","ticks","reads"))
        result=dict(singles={m:dict(A=aggregate(q[:4]),B=aggregate(q[4:]))for m,q in singles.items()},comparisons={},chains={})
        for l,r in (("stock","first_only"),("first_only","cap1"),("stock","cap1")):
            pairs=[comparison(a,b)for a,b in zip(singles[l],singles[r])]
            result["comparisons"][l+"_vs_"+r]={k:sum(x[k]for x in pairs)for k in pairs[0]}
        for m,q in singles.items():
            assert all(x["mode"]==m for x in q)
            for x in q:check_call(x)
            out["physical_ticks"]+=sum(x["ticks"]for x in q);out["native_free_calls"]+=len(q)
        assert set(chains)=={"0","1"}
        for n,arms in chains.items():
            assert set(arms)==set(ARMS)
            result["chains"][n]={}
            seed_owner=singles["stock"][0]["before"]
            for m,q in arms.items():
                assert len(q)==3 and q[0]["before"]==seed_owner
                assert [z["mode"]for z in q]==(["cap1"]*3 if m=="all_cap1"else["stock",m,"stock"])
                assert q[0]["key"]==q[2]["key"] and q[0]["key"]!=q[1]["key"]
                assert all(a["after"]==b["before"]for a,b in zip(q,q[1:]))
                assert all(z["before"]!=z["after"]for z in q)
                for x in q:check_call(x)
                result["chains"][n][m]=dict(exact_by_turn=[z["exact"]for z in q],
                    eventful_by_turn=[z["eventful"]for z in q],eos_by_turn=[z["eos"]for z in q],
                    ticks_by_turn=[z["ticks"]for z in q],**aggregate(q))
                # Distinct output fields: boolean arrays and aggregate counts.
                out["physical_ticks"]+=sum(x["ticks"]for x in q);out["native_free_calls"]+=len(q)
            for m in MODES[1:]:
                assert arms[m][0]==arms["stock"][0]
            result["chains"][n]["stock_vs_all_cap1_receipts"]=[
                dict(entry_owner_equal=a["before"]==b["before"],
                     outside_equal=a["outside"]==b["outside"],
                     all_read_receipts_equal=a["reads"]==b["reads"],
                     first_onset_window_equal=a["groups"][0][0]["frames"]==b["groups"][0][0]["frames"])
                for a,b in zip(arms["stock"],arms["all_cap1"])]
        out["stages"][stage]=result
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=summarize(json.loads(a.raw.read_text()),json.loads(a.prior.read_text()))
    a.out.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(o,indent=2))
