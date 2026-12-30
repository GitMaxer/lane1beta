"""Actual pinned raw bridge + sparse index composition, independent source-stream replay."""
from pathlib import Path
import gzip,base64,hashlib,time
from dataclasses import asdict
import json

def execute(base):
    base=Path(base)
    mod,patched_sha=load_receiver(base/"next_role/raw_bridge_v3.py")
    har=(base/"next_role/raw_harness_v2.py").read_text(encoding="utf-8")
    if hashlib.sha256(har.encode()).hexdigest()!="fe32548c8052a9b9334d8ada71fc84eaf7d6cea8e2ed919d5bc43a2cd2547297":
        raise RuntimeError("unreviewed fixture")
    # Independent engine per run. Capture exact index stats without adding
    # hidden branch/state to authored fixture.
    def run_fixture(seed,cls):
        objects=[]
        class Capture(cls):
            def __init__(self,*a,**kw):
                super().__init__(*a,**kw);objects.append(self)
        ns=dict(mod.__dict__);ns["RawRoleCore"]=Capture
        exec(compile(har,str(base/"next_role/raw_harness_v2.py"),"exec"),ns)
        z=ns["fixture"](seed)
        assert len(objects)==1
        return z,objects[0]
    manifests=json.loads((base/"next_role/MANIFEST.json").read_text())
    historical={r["seed"]:r["raw_sha"] for r in manifests["raw"]}
    summary=[];full=[]
    for seed in (1123,1129,1151):
        a,stock=run_fixture(seed,mod.RawRoleCore)
        b,indexed=run_fixture(seed,indexed_receiver(mod,False))
        c,shadow=run_fixture(seed,indexed_receiver(mod,True))
        raw=mod.canonical(a).encode()
        assert hashlib.sha256(raw).hexdigest()==historical[seed]
        assert mod.canonical(b)==mod.canonical(a)==mod.canonical(c)
        assert indexed.index_builds==shadow.index_builds
        assert shadow.audit and all(r["result"]["execution_permitted"] is False for r in shadow.audit)
        assert len({r["epoch"]for r in shadow.audit})==shadow.index_builds
        counts=Counter(r["result"]["status"]for r in shadow.audit)
        summary.append({"seed":seed,"shared_fixture_sha":hashlib.sha256(raw).hexdigest(),"queries":len(a["queries"]),"complete_raw_equal":True,
            "full_answer_comparisons":len(shadow.audit),"full_answer_status":dict(counts),"projection_index_builds":shadow.index_builds})
        full.append({"seed":seed,"full_actual_answer_comparisons":shadow.audit})
    # Separate live source revision sequence from a recorded actual public synthetic cohort.
    # Replay every independent raw witness, actual literal byte map and chart path.
    a,_=run_fixture(1123,mod.RawRoleCore)
    def rebuild(cls):
        k=cls(mod.RawRoleCore.__init__.__defaults__[0])
        for identity,v in a["anchors"].items():k.add_anchor(identity,v)
        for src in a["source_log"]:
            if src["operation"]!="append":break
            k.apply(mod.Source(**src))
        for path in a["paths"]:k.register_path(tuple(path))
        return k
    s=rebuild(mod.RawRoleCore);i=rebuild(indexed_receiver(mod,True))
    q={x["panel"]:x for x in a["queries"] if x["panel"]!="random"}
    live=[]
    def pair(label,*panels):
        out={}
        for panel in panels:
            z=q[panel]
            x=s.ask(z["id"],z["raw"]);y=i.ask(z["id"],z["raw"])
            assert mod.canonical(x)==mod.canonical(y)
            out[panel]=x
        live.append({"label":label,"epoch":s.epoch,"receipts":out,"index_builds":i.index_builds})
        return out
    def both(z):
        assert s.apply(z)==i.apply(z)
        assert s.epoch==i.epoch
    before=pair("baseline","swap0","swap1","negative","combined-edit","conjunction")
    old=before["swap0"];assert s.validate(old)==i.validate(old)==True
    # Source correction of occurrence o0 to the independently observed raw
    # role-swapped wording of o1; two actual source correction records in the
    # synthetic experiment, original independent witness groups preserved.
    o0=sorted([z for z in s._active("fact") if z.subject=="o0"],key=lambda x:x.witness)
    o1=sorted([z for z in s._active("fact") if z.subject=="o1"],key=lambda x:x.witness)
    assert len(o0)==len(o1)==2
    for j,w in enumerate(o0):
        both(mod.Source("live-correct-"+str(j),w.witness,w.group,w.subject,w.kind,w.revision+1,"replace",o1[j].payload))
        now=pair("one-source-disagreement" if j==0 else "two-source-correction","swap0","swap1")
        if j==0:assert now["swap0"]["status"]==now["swap1"]["status"]=="conflict"
        else:
            assert now["swap0"]["status"]==now["swap1"]["status"]=="observed"
            assert now["swap0"]["occurrences"]==("o5",)
            assert set(now["swap1"]["occurrences"])=={"o0","o1"}
            orig=next(rr for occ,rr in now["swap1"]["source_proof"] if occ=="o0")
            assert {r[3]for r in orig}=={1} # original source rev, never projection-local 0
    assert not s.validate(old) and not i.validate(old)
    revised=now["swap1"]
    for j,w in enumerate(o1):
        both(mod.Source("live-retract-"+str(j),w.witness,w.group,w.subject,w.kind,w.revision+1,"retract",{}))
        after=pair("retract-old-"+str(j),"swap1")
        assert after["swap1"]["status"]=="observed" and after["swap1"]["occurrences"]==("o0",)
    assert not s.validate(revised) and not i.validate(revised)
    # Replay historical source event cannot revive.
    epoch=s.epoch
    both(o1[0]);assert s.epoch==epoch
    pair("historical-replay","swap1")
    # Active query source retraction: no new authority and no backend call.
    witness=next(z for z in s._active("query") if z.subject==q["swap0"]["id"])
    both(mod.Source("live-query-retract",witness.witness,witness.group,witness.subject,witness.kind,witness.revision+1,"retract",{}))
    old_calls=len(i.audit)
    z=pair("query-retracted","swap0")
    assert z["swap0"]["status"]=="no_authority" and len(i.audit)==old_calls
    # A subsequent still-authorized query must discard the prior index epoch.
    prior_build=i.index_builds;pair("other-query-after-retraction","swap1");assert i.index_builds==prior_build+1
    # Qualified chart observation revoked: previously derived two-edit
    # transport cannot be served from old index or old Cue registration.
    target=q["combined-edit"];old=pair("before-closure-revoke","combined-edit")["combined-edit"]
    selected=[]
    for path in a["paths"]:
        if len(path)==3:
            for eid in path:
                r=s._current(eid)
                if r is not None and r.payload["stage"]=="cal":selected.append(r)
    for j,r in enumerate({x.event:x for x in selected}.values()):
        both(mod.Source("live-chart-retract-"+str(j),r.witness,r.group,r.subject,r.kind,r.revision+1,"retract",{}))
    after=pair("closure-retracted","combined-edit","swap1");assert after["combined-edit"]["status"]=="unknown"
    assert not s.validate(old) and not i.validate(old)
    # Corrupted direct mutation of projected WitnessFabric must retain index's
    # preexisting unscoped-evidence rejection, but raw adapter never exports k.
    assert i._index.owner is i._projection_cache[1][0]
    for scope in sorted(i._index.scopes):i._index.verify_scope(scope)
    return {"schema":"raw-role-index-composition-v1","patched_receiver_sha":patched_sha,"pinned_raw":BRIDGE_SHA,"pinned_index":INDEX_SHA,"pinned_core":CORE_SHA,
        "fixture_summary":summary,"full_fixtures":full,"live":live,"live_full_answers":i.audit,"live_index_builds":i.index_builds}
