"""Focused tests on actual final raw source ledgers and pinned root integration."""
def test_fixture(z):
    n=0
    def ck(ok):
        nonlocal n
        n+=1
        if not ok:raise AssertionError((z["seed"],n))
    ck(z["counts"]["2"]==dict(correct=48,wrong=0,refused=0))
    ck(z["counts"]["0"]["correct"]==45 and z["counts"]["1"]["correct"]==46)
    ck(z["overlap_rejected"])
    byevent={s["event"]:s for s in z["source_log"]}
    for q in z["queries"]:
        result=q["arms"]["2"]["result"]
        ck(q["arms"]["2"]["ok"]);ck(not result["execution_permitted"])
        if result["status"] in ("observed","observed_negative") and result["identity"] is not None:
            ck(len(result["query_proof"])>=2 and len({x[2]for x in result["query_proof"]})>=2)
            for o,rr in result["source_proof"]:
                ck(len({x[2]for x in rr})>=2)
                for event,witness,group,revision,raw,chart,ground in rr:
                    s=byevent[event]
                    ck((s["subject"],s["witness"],s["group"],s["revision"],s["payload"]["raw"])==(o,witness,group,revision,raw))
                    ck(s["kind"]=="fact" and all(byevent[x[0]]["kind"]=="chart" for x in chart))
                    for span in s["payload"]["spans"]:
                        ck(raw.encode()[span["byte_start"]:span["byte_end"]].decode()==span["literal"])
        if q["panel"] in ("combined-edit","combined-reverse"):
            ck(result["chart_status"]=="conditional_chart" and len(result["chart_proof"])>=8)
            ck(q["arms"]["0"]["result"]["status"]=="unknown" and q["arms"]["1"]["result"]["status"]=="unknown")
        if q["panel"]=="negative":
            ck(result["status"]=="observed_negative" and result["direction"]==())
    qmap={q["panel"]:q for q in z["queries"] if q["panel"]!="random"}
    ck(qmap["swap0"]["arms"]["2"]["result"]["identity"]!=qmap["swap1"]["arms"]["2"]["result"]["identity"])
    ck(qmap["swap0"]["arms"]["2"]["result"]["direction"]==qmap["swap1"]["arms"]["2"]["result"]["direction"])
    ck(qmap["multiplicity"]["arms"]["2"]["result"]["status"]=="observed")
    ck(qmap["weak-query"]["arms"]["2"]["result"]["status"]=="no_authority")
    ck(qmap["held-family"]["arms"]["2"]["result"]["status"]=="unknown")
    ck(qmap["missing-context"]["arms"]["2"]["result"]["status"]=="unknown_scope")
    ck(qmap["conflict"]["arms"]["2"]["result"]["status"]=="conflict")
    ck(qmap["weak-alt"]["arms"]["2"]["result"]["status"]=="insufficient_evidence")
    lc=z["lifecycle"];ck(lc["valid_before"] and lc["stale"] and lc["after_combination"]["status"]=="unknown")
    ck(lc["after_query"]["status"]=="no_authority")
    ck(lc["fact_stale"] and lc["after_fact"]["status"]=="observed" and len(lc["after_fact"]["occurrences"])<len(lc["old_fact"]["occurrences"]))
    ck(lc["alias_after"]["status"]=="ambiguous")
    # Replay current source state as before lifecycle, then revoke one actual
    # fact-chart witness: stale historical interpretation must not silently survive.
    c=RawRoleCore(ROLES)
    for k,v in z["anchors"].items():c.add_anchor(k,v)
    for s in z["source_log"]:
        if s["operation"]!="append":break
        ck(c.apply(Source(**s)))
    for p in z["paths"]:c.register_path(tuple(p))
    q=qmap["swap0"];before=c.ask(q["id"],q["raw"]);ck(before["status"]=="observed")
    source=next(s for s in c._active("chart") if s.subject=="chart:fact:0")
    c.apply(Source("test-retract",source.witness,source.group,source.subject,source.kind,source.revision+1,"retract",{}))
    after=c.ask(q["id"],q["raw"]);ck(after["status"]=="insufficient_evidence" and not c.validate(before))
    ck(c.ask("not-observed",q["raw"])["status"]=="no_authority")
    epoch=c.epoch
    try:c.apply(Source("bad","bad-w","bad-g","qbad","query",0,"append",{"raw":"x","spans":[dict(literal="y",byte_start=0,byte_end=1,anchor=next(iter(z["anchors"])),kind="identity")]}))
    except ValueError:pass
    else:raise AssertionError("bad source admitted")
    ck(c.epoch==epoch)
    # Duplicate replay cannot restore a revoked source.
    original=byevent[source.event];ck(not c.apply(Source(**original)));ck(c.ask(q["id"],q["raw"])["status"]=="insufficient_evidence")
    return n
