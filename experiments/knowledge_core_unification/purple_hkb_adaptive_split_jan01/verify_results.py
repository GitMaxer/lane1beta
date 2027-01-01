"""Validate sealed split outcomes and every admitted model/transition cap."""
import json
from pathlib import Path
def verify(path):
    d=json.loads(path.read_text());a=d["actual"];r=d["split"];actual=a["adaptive"]
    assert d["source_a"]["source_receipts"]==d["source_b"]["source_receipts"]==8256
    assert actual["outside"]==a["packed_no_split"]["outside"]==a["fixed"]["outside"]
    assert r["heap"]<=4096 and r["joint_heap"]<=8192
    mode=d["mode"];scope=sum(actual["scope"].values());structured=mode=="structured"and d["enriched"]
    if structured:
        assert d["actual_layout"]==d["hidden"] and actual["scope"]["near_exact"]==scope
        assert all(a[k]["scope"]["near_exact"]==0 for k in ("packed_no_split","fixed","single_A","single_B"))
        assert all(v["scope"]["near_exact"]==0 for v in d["global_actual"].values())
        assert len(r["guard"])==2 and all(v["active"]for v in r["guard"].values())
        l=d["lifecycle"];assert l["old_handles_stale"]and l["sibling_exact"]and l["after"]["scope"]["near_exact"]==scope and l["after"]["outside"]==actual["outside"]
        assert 0 in l["source_conflict_affected"]and 1 in l["unaffected"]
        for k in ("source_reissue","delayed","admitted","guard_revoke_restore"):
            assert l[k]["heap"]<=4096 and l[k]["joint_heap"]<=8192
        if "source_B_conflict_affected"in l:
            assert 0 in l["source_B_conflict_affected"]and 1 in l["source_B_conflict_affected"]
            assert l["source_B_reissue"]["heap"]<=4096 and l["source_B_reissue"]["joint_heap"]<=8192
    elif mode=="single":
        assert d["actual_layout"]==[255,0] and actual["scope"]["near_exact"]==scope
    else:
        assert d["actual_layout"]==[255,0] and actual["scope"]["near_exact"]==0
    assert not any(v["guard_active"]for v in d["local_controls"].values())
    if "local_split_controls"in d:
        assert not any(v["guard_active"]for v in d["local_split_controls"].values())
        assert all(v["work"]<=30000000 for v in d["local_split_controls"].values())
    assert d["target_check"]["chains"]==sum(d["target_counts"][:2]) and d["guard_check"]["chains"]==d["target_counts"][2]
    return dict(seed=d["rep"],mode=mode,layout=d["actual_layout"],scope=actual["scope"],outside=actual["outside"],heap=r["heap"],work=r["work"],local_split_controls="local_split_controls"in d)
if __name__=="__main__":
    p=Path(__file__).parent
    files=sorted(p.glob("final*.json"))+sorted(p.glob("locked*.json"))
    print(json.dumps([verify(f)for f in files if f.stat().st_size],indent=2))
