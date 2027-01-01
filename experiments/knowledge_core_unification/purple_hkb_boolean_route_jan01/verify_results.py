"""Verify actual source-qualified high-order route evidence without refitting."""
import json
from pathlib import Path
from statistics import median
def cap(r):assert r["heap"]<=4096 and r["joint_heap"]<=8192
def verify(path):
    d=json.loads(path.read_text());a=d["actual"];r=d["split"];actual=a["adaptive"]
    assert d["source_a"]["source_receipts"]==d["source_b"]["source_receipts"]==8256
    assert actual["outside"]==a["packed_no_split"]["outside"]==a["fixed"]["outside"]==a["unrestricted_lookup"]["outside"]
    # No false precision in any evaluated actual read arm; explicit
    # refusals remain visible. Refuse scientific promotion on any error.
    for z in list(a.values())+list(d["global_actual"].values()):
        assert not z["scope"].get("false_precision")and not z["outside"].get("false_precision")
    for k in ("split","lookup","single_axis","fixed","initial_fixed","no_split"):cap(d[k])
    assert d["lookup_discovery"]["work"]+d["lookup"]["work"]<=30000000
    if "guided"in d:
        cap(d["guided"]);assert d["lookup_discovery"]["work"]+d["guided"]["work"]<=30000000
        assert a["guided"]["scope"]==actual["scope"]and a["guided"]["outside"]==actual["outside"]
    assert not any(v["guard_active"]for v in d["local_controls"].values())
    assert not any(v["guard_active"]for v in d["local_given_route_controls"].values())
    assert not d["tree_lookup"]["tree"]["active"]and not d["tree_lookup"]["exact_lookup"]["active"]
    assert d["target_check"]["chains"]==sum(d["target_counts"][:2])and d["guard_check"]["chains"]==d["target_counts"][2]
    l=d["lifecycle"]
    if "skipped"not in l:
        assert l["old_handles_stale"]and l["sibling_exact"]and l["after"]["scope"]["refused"]==0 and l["after"]["outside"]==actual["outside"]
        assert not l["after"]["scope"].get("false_precision")and not l["after"]["outside"].get("false_precision")
        assert 0 in l["source_conflict_affected"]and 1 in l["unaffected"]
        assert 0 in l["source_B_conflict_affected"]and 1 in l["source_B_conflict_affected"]
        for k in ("source_reissue","source_B_reissue","delayed","admitted","guard_revoke_restore"):cap(l[k])
    if d["mode"] in ("random","threeway")or d["enriched"]is False:
        assert actual["scope"]["near_exact"]==a["unrestricted_lookup"]["scope"]["near_exact"]==0
    if "guard_acquisition"in d and d["guard_acquisition"].get("recovered"):
        g=d["guard_acquisition"];assert g["acquired_receipts"]==6 and g["exact_unaffected"] and not g["affected"]
        assert g["after"]["scope"]["refused"]==0 and g["after"]["outside"]==actual["outside"]
        assert g["guard_check"]["chains"]==d["target_counts"][2]+1
        cap(g["admission"])
    return dict(seed=d["rep"],mode=d["mode"],enriched=d["enriched"],route=d["actual_layout"],lookup=d["lookup_layout"],scope=actual["scope"],lookup_scope=a["unrestricted_lookup"]["scope"],outside=actual["outside"],
                formula_work=r["work"],lookup_work=d["lookup_discovery"]["work"]+d["lookup"]["work"],heap=max(r["heap"],d["lookup"]["heap"]),acquired=d.get("guard_acquisition",{}).get("recovered",False))
if __name__=="__main__":
    p=Path(__file__).parent
    files=sorted(p.glob("final*.json"))+sorted(p.glob("locked*.json"))
    print(json.dumps([verify(f)for f in files if f.stat().st_size],indent=2))
