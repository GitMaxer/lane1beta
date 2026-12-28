"""Independent actual sensory input, native row manifest and restored query replay audit."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch

from ziwago.organism.trainer_handoff import data_sha256


def audit(rows):
    assert len({r["source_sha256"] for r in rows})==1
    samples=[]
    for r in rows:
        m=r["manifest"];pin=r["manifest_sha256"];assert data_sha256(m)==pin
        assert m["source_sha256"]==r["source_sha256"] and r["native_save"]["valid"] and r["native_load"]["valid"]
        n=r["load"];w=m["width"];x=np.random.default_rng(r["seed"]).normal(size=(n+8,w)).astype(np.float32)
        q=x+.35*np.random.default_rng(r["seed"]+10000).normal(size=x.shape).astype(np.float32)
        eids=[a["eid"] for a in r["writes"]];assert len(eids)==len(set(eids))==n==m["records"]==m["actual_writes"]
        source={a["eid"]:a for a in m["rows"]}
        for i,a in enumerate(r["writes"]):
            aid=a["eid"];manifest=source[aid]
            for k in ("row_index","row_sha256","address_id","input_sha256"):assert manifest[k]==a[k]
            assert a["input_sha256"]==data_sha256(torch.from_numpy(x[i])) and a["tick"]==i+1 and a["writer_count"]==i+1
        assert r["before"]==r["after"]
        report=r["after"];assert report["proof"]["manifest_sha256"]==pin and report["proof"]["records"]==n
        assert report["dual_ticks"]==report["hippo_ticks"]==n+8 and report["life_chemical_ticks"]==0
        assert r["exact_actual_dual_writes"]==n and r["life_chemical_writes"]==0
        known_correct=known_wrong=known_abstain=unknown_admit=0;dots=0
        for i,a in enumerate(report["rows"]):
            assert a["input_sha256"]==data_sha256(torch.from_numpy(q[i]))
            assert a["eligible_ids"]==sorted(eids) and not a["rejected"] and a["target_blind"] and a["dht"] is None
            assert a["actual_ca3_tick"]==a["actual_dual_tick"]==a["tick"]==n+i+1
            xv=x[:n].astype(np.float64);v=q[i].astype(np.float64)
            scores=(xv@v)/(np.linalg.norm(xv,axis=1)*np.linalg.norm(v))
            ranked=sorted(zip(eids,scores),key=lambda p:(-p[1],p[0]));first,score=ranked[0]
            chosen=first if score>=.75 and score>ranked[1][1] and score-ranked[1][1]>=.2 else None
            assert a["chosen_eid"]==chosen
            cert=a["certificate"];assert not cert.get("bound_violation",False)
            for eid,value in cert.get("evaluated_scores",[]):
                assert math.isclose(value,float(scores[eids.index(eid)]),rel_tol=0.,abs_tol=1e-10)
            dots+=cert["exact_evaluations"]
            assert a["output_sha256"]==a["actual_ca3_sha256"]
            bits=torch.tensor(a["returned_bits"],dtype=torch.float32)
            assert a["output_sha256"] in (data_sha256(bits),data_sha256(bits.unsqueeze(0)))
            if i<n:
                if chosen==eids[i]:known_correct+=1
                elif chosen is None:known_abstain+=1
                else:known_wrong+=1
            elif chosen is not None:unknown_admit+=1
        assert {a["label"] for a in r["negatives"]}=={"wrong_manifest_pin","wrong_source_pin","wrong_owner_pin","changed_raw_anchor","stale_address"}
        samples.append(dict(seed=r["seed"],load=n,width=w,actual_dual_writes=n,actual_dual_reads=2*(n+8),life_chemical_ticks=0,
                            exact_restore_decisions=n+8,known_correct=known_correct,known_wrong=known_wrong,known_abstain=known_abstain,
                            unknown_admit=unknown_admit,unknown_total=8,exact_dots_per_arm=dots,total_full_dots_per_arm=n*(n+8),
                            negatives=len(r["negatives"]),checkpoint_bytes=r["checkpoint_bytes"],manifest_sha256=pin))
    sums={k:sum(r[k] for r in samples) for k in ("actual_dual_writes","actual_dual_reads","exact_restore_decisions","known_correct","known_wrong",
          "known_abstain","unknown_admit","unknown_total","exact_dots_per_arm","total_full_dots_per_arm","negatives")}
    return dict(status="AUDITED_NATIVE_EXACT_SENSORY_MANIFEST",source_sha256=rows[0]["source_sha256"],samples=samples,sums=sums,
                G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text())["fixtures"])
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
