"""Pure receipt-policy invariants; no synthetic physical outcomes claimed."""
import copy,pytest
from tools.probes.cam_terminal_capture_recovery_probe import recovery_decision

def row(ticks,hashes,eventful,windows,prefix=(9,),q="q",pos=1):
    return dict(pos=pos,prefix=list(prefix),q_sha=q,ticks=ticks,source_frame_sha256=hashes,eventful=eventful,
                delivery=dict(dwell=dict(recovery_windows=windows)))

def test_recovery_requires_exact_silent_primary_and_real_later_event():
    base=row([1,2],["a","b"],False,[])
    x=row([1,2,3,4],["a","b","c","d"],True,[
        dict(window=0,actual_ticks=2,final_zonal_event=False),dict(window=1,actual_ticks=2,final_zonal_event=True)])
    assert recovery_decision(base,x)==dict(primary_prefix_exact=True,direct_recovery=True,adopted=True,status="direct_adopted")
    bad=copy.deepcopy(x);bad["source_frame_sha256"][0]="other"
    assert not recovery_decision(base,bad)["adopted"] and recovery_decision(base,bad)["status"]=="nonidentical_primary"
    early=copy.deepcopy(x);early["delivery"]["dwell"]["recovery_windows"][0]["final_zonal_event"]=True
    assert not recovery_decision(base,early)["adopted"]
    silent=copy.deepcopy(x);silent["eventful"]=False;silent["delivery"]["dwell"]["recovery_windows"][1]["final_zonal_event"]=False
    assert not recovery_decision(base,silent)["adopted"]
    with pytest.raises(ValueError):recovery_decision(dict(base,eventful=True),x)
    with pytest.raises(ValueError):recovery_decision(base,dict(x,prefix=[7]))

def test_admission_independent_reconstructs_unadmitted_silent_case():
    import gzip,json
    from pathlib import Path
    from tools.probes.cam_terminal_capture_recovery_audit import expected_admission
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    raw=json.loads(gzip.decompress((base/"cam_phase114_factorial_alternate_2026-12-28.json.gz").read_bytes()))
    f=raw["fixtures"][0]
    assert f["seed"]==1463
    for a in f["arms"].values():
        admission,selected,protected=expected_admission(f,a["fit"])
        assert admission==a["admission"] and selected==protected==[]

def test_minimum_train_cap_never_uses_held_metrics():
    from tools.probes.cam_terminal_capture_recovery_probe import CAPS,minimum_train_cap
    # Pure selection contract only; actual physical receipts are tested in the archive.
    arms={f"cap{n}":dict(cap=n,update=None,selected=[],protected=[],rows=object()) for n in CAPS}
    assert minimum_train_cap(arms) is None
    arms["cap1"]["update"]=dict(status="certified_infeasible")
    for n in (2,4):arms[f"cap{n}"].update(update=dict(status="certified_feasible",protected_exact=True),selected=[(1,"A",0)],protected=[(1,"A",1)])
    assert minimum_train_cap(arms)==2
    arms["cap0"].update(update=dict(status="already_satisfied",protected_exact=True),selected=[(1,"A",0)],protected=[(1,"A",1)])
    assert minimum_train_cap(arms)==0
    arms["cap0"]["protected"]=[]
    with pytest.raises(ValueError):minimum_train_cap(arms)

def test_actual_native_selective_terminal_recovery_archive():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_terminal_capture_recovery_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive";rows=[]
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase115_terminal_capture_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase115_terminal_capture_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        result=json.loads(json.dumps(audit(raw)));rows.extend(result)
        for a,b in zip(result,saved["rows"],strict=True):
            for k in ("seed","fixture_variant","eligible_silent","actual_capture","train_min_cap"):assert a[k]==b[k]
            for m in a["arms"]:
                aa,bb=a["arms"][m],b["arms"][m]
                assert {k:v for k,v in aa.items() if k!="native"}=={k:v for k,v in bb.items() if k!="native"}
                assert aa["native"]["arms"]==bb["native"]["arms"]
                ca,cb=aa["native"]["certificate"],bb["native"]["certificate"]
                if ca is None:assert cb is None
                else:assert ca["status"]==cb["status"] and ca["writes"]==cb["writes"]
    assert [r["seed"] for r in rows]==[1283,1463,1471,1493,1499]
    assert [r["train_min_cap"] for r in rows]==[None,1,0,0,0]
    hard=rows[1];assert hard["eligible_silent"]==15
    cells=[hard["arms"][f"cap{n}"] for n in (0,1,2,4)]
    assert [a["adopted"] for a in cells]==[0,10,15,15]
    assert [a["extra_ticks"] for a in cells]==[0,30,40,40]
    assert [a["counts"]["eventful_terminal"] for a in cells]==[6,16,21,21]
    assert [a["counts"]["natural_known_eos"] for a in cells]==[3,7,8,8]
    assert all(a["nonidentical_primary"]==0 for a in cells)
    assert [a["native"]["arms"]["learned_phase_aligned"]["known_supported_exact"] for a in cells]==[0,3,3,3]
    assert [a["native"]["arms"]["learned_phase_aligned"]["invalid_halt"] for a in cells]==[0,3,3,3]
    assert sum(r["actual_capture"]["free_rollouts"] for r in rows)==150
    assert sum(r["actual_capture"]["probe_ticks"] for r in rows)==2210
