"""Verify exact GitHub Y220 artifact and independently aggregate all cloned margins."""
import hashlib,json,sys,zipfile,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ZIP_SHA="31d4dd5fbc0465cbfc132a435672f48a0a9614b81c02497e998725e86cf69eb7"
def audit(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==ZIP_SHA
    prior=json.loads((ROOT/"y192/actual.json").read_text())
    out={};ref={}
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist())=={"direct.json","scalar.json"}
        for mode in ("direct","scalar"):
            cohort=json.loads(z.read(mode+".json"))
            assert [(d["seed"],d["mode"])for d in cohort]==[(3803,"stock"),(3803,"sorted"),(3809,"stock"),(3809,"sorted")]
            all_rows=[]; cohorts=[]
            for d in cohort:
                seed=d["seed"]; arm=d["mode"]
                original=next(p[arm]for p in prior if p["seed"]==seed)
                assert original["raw_sha256"]==d["raw_sha256"]and original["source_keys"]==d["source_keys"]and d["teacher_floor"]==mode
                old={u["lesson_id"]:u for u in original["updates"]if u["role"]=="ONSET"}
                assert len(old)==len(d["updates"])
                rows=[]
                for u in d["updates"]:
                    v=old[u["lesson_id"]]; assert u["weight_before"]==v["weight_before"]
                    before=np.array([r["before"]for r in v["records"]])
                    native=np.array([r["after"]for r in v["records"]])
                    scalar=np.array(u["scalar_margins"]); direct=np.array(u["candidate"]["cloned_margin"]); q=np.array(u["compact"]["cloned_margin"])
                    assert np.max(np.abs(before-u["margins_before"]))<3e-5
                    key=(seed,arm,u["lesson_id"])
                    if mode=="direct": ref[key]=u["candidate"]["cloned_W_sha"]
                    else: assert ref[key]==u["candidate"]["cloned_W_sha"]
                    eligible=np.array([k in u["eligible"]for k in d["source_keys"]],bool)
                    assert np.all(q>=direct-3e-5)and np.all(q>=scalar-3e-5)
                    assert not np.any((direct>0)&(q<=0))
                    assert np.all(q[eligible]>=np.minimum(before,.01)[eligible]-3e-5)and np.all(q[eligible]>0)
                    assert u["compact"]["teacher_dot"]>=(u["candidate"]["teacher_dot"]if mode=="direct"else u["scalar_dot"])-1e-6
                    opp=(before<=0)&(native>before+1e-5); target=np.minimum(.01,native)
                    r=dict(rows=int(opp.sum()),native_crossings=int(np.sum(opp&(native>0))),scalar_crossings=int(np.sum(opp&(scalar>0))),direct_crossings=int(np.sum(opp&(direct>0))),candidate_crossings=int(np.sum(opp&(q>0))),scalar_deficit=float(np.maximum(0,target[opp]-scalar[opp]).sum()),direct_deficit=float(np.maximum(0,target[opp]-direct[opp]).sum()),candidate_deficit=float(np.maximum(0,target[opp]-q[opp]).sum()),accepted=int(u["compact"]["opportunity"]["accepted"]),teacher_scalar=u["scalar_dot"],teacher_direct=u["candidate"]["teacher_dot"],teacher_candidate=u["compact"]["teacher_dot"],direct_ms=u["candidate"]["proposal_ms"],candidate_ms=u["compact"]["proposal_ms"],positive_loss=int(np.sum((direct>0)&(q<=0))),positive_gain=int(np.sum((direct<=0)&(q>0))))
                    witness=u["compact"]["actual_opportunity"]
                    for key2 in ("rows","native_crossings","scalar_crossings","direct_crossings","candidate_crossings"):
                        assert r[key2]==witness[key2]
                    for key2 in ("scalar_deficit","direct_deficit","candidate_deficit"):
                        assert abs(r[key2]-witness[key2])<36*3e-5
                    if seed==3803 and arm=="sorted" and u["lesson_id"]=="wave7-7-train-1-5-giver-0":
                        i=d["source_keys"].index("train-2-2-giver-0");out[mode+"_target"]={k:float(a[i])for k,a in [("before",before),("native",native),("scalar",scalar),("direct",direct),("candidate",q)]}
                        out[mode+"_target"].update(teacher_candidate=r["teacher_candidate"],teacher_direct=r["teacher_direct"],teacher_scalar=r["teacher_scalar"])
                    rows.append(r);all_rows.append(r)
                cohorts.append(dict(seed=seed,arm=arm,n=len(rows),**{k:sum(r[k]for r in rows)for k in rows[0]}))
            assert len(all_rows)==46
            out[mode]=dict(n=46,cohorts=cohorts,**{k:sum(r[k]for r in all_rows)for k in all_rows[0]},candidate_median_ms=statistics.median(r["candidate_ms"]for r in all_rows),direct_median_ms=statistics.median(r["direct_ms"]for r in all_rows))
    return dict(status="EXACT_Y220_GITHUB_ARTIFACT_INDEPENDENT_MARGIN_AGGREGATION",zip_sha256=ZIP_SHA,execution_permitted=False,**out)
if __name__=="__main__":
    r=audit(Path(sys.argv[1])); print(json.dumps(r,sort_keys=True,indent=2))
