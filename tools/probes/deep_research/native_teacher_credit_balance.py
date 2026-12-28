"""V595: validate actual native terminal/content teacher credit receipts.

No new learning rule, weighting or EOS policy. Matched stock training recovery
experiments report target-level event coverage, native scored updates, loss
and physical recovery overhead separately from independent free generation.
"""
from __future__ import annotations
import math

def summarize_teacher_credit(report,expected_ids,eos,*,declared_windows):
    if (type(report) is not dict or type(expected_ids) is not tuple or len(expected_ids)<2
            or any(type(t) is not int or t<0 for t in expected_ids)
            or type(eos) is not int or expected_ids[-1]!=eos or eos in expected_ids[:-1]
            or type(declared_windows) is not int or not 0<=declared_windows<=2):
        raise ValueError("teacher credit scope")
    pairs=report.get("pair_training_statuses")
    if type(pairs) is not list or len(pairs)!=1 or type(pairs[0]) is not dict:
        raise ValueError("teacher credit requires one native pair report")
    receipts=pairs[0].get("token_credit_receipts")
    if type(receipts) is not list or len(receipts)!=len(expected_ids):
        raise ValueError("teacher credit missing observed target positions")
    groups={"content":{"positions":0,"eventful":0,"scored":0,"eventless":0,"not_updated":0,"loss_sum":0.},
            "eos":{"positions":0,"eventful":0,"scored":0,"eventless":0,"not_updated":0,"loss_sum":0.}}
    for pos,(target,row) in enumerate(zip(expected_ids,receipts,strict=True)):
        if (type(row) is not dict or type(row.get("target_position")) is not int or row["target_position"]!=pos
                or type(row.get("target_token_id")) is not int or row["target_token_id"]!=target
                or row.get("prefix_ids")!=list(expected_ids[:pos]) or type(row.get("mesh_event_available")) is not bool
                or row.get("cue_source")!="mesh_presented_input"):
            raise ValueError("teacher credit native target/prefix receipt mismatch")
        status=row.get("loss_status");loss=row.get("loss");event=row["mesh_event_available"]
        if (status not in ("scored","eventless","not_updated")
                or (status=="scored" and (event is not True or type(loss) not in (int,float) or not math.isfinite(loss) or loss<0))
                or (status!="scored" and loss is not None)
                or (status=="eventless" and event is not False)):
            raise ValueError("teacher credit inconsistent native event/loss receipt")
        g=groups["eos" if target==eos else "content"]
        g["positions"]+=1;g["eventful"]+=int(event);g[status]+=1
        if status=="scored":g["loss_sum"]+=float(loss)
    scored=sum(x["scored"] for x in groups.values())
    updates=report.get("spiking_token_updates");extra=report.get("spiking_recovery_extra_windows");recovered=report.get("spiking_recovered_tokens")
    if (type(updates) is not int or updates!=scored
            or type(extra) is not int or not 0<=extra<=declared_windows*len(expected_ids)
            or type(recovered) is not int or not 0<=recovered<=min(len(expected_ids),extra)):
        raise ValueError("teacher credit native update/recovery counters mismatch")
    return dict(content=groups["content"],eos=groups["eos"],updates=updates,
                actual_extra_windows=extra,actual_recovered_tokens=recovered,
                declared_windows=declared_windows,release_permitted=False)
