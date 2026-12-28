"""Audit actual sensory identity admission and independent pre-grid score reproduction."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256


def select(ranks,p):
    if len(ranks)<2:return None
    (eid,score),(_,runner)=ranks[:2]
    return eid if score>=p["threshold"] and score>runner and score-runner>=p["margin"] else None


def inputs(seed,load,noise):
    anchors=np.random.default_rng(seed).normal(size=(load+8,32)).astype(np.float32)
    return anchors[:load],anchors+noise*np.random.default_rng(seed+10000).normal(size=anchors.shape).astype(np.float32)


def check_scores(row,receipts):
    anchor,queries=inputs(row["seed"],row["load"],row["noise"])
    ids=row["eids"];a=anchor.astype(np.float64);a/=np.linalg.norm(a,axis=1,keepdims=True)
    for i,(query,rec) in enumerate(zip(queries,receipts,strict=True)):
        assert rec["input_sha256"]==data_sha256(torch.from_numpy(query))
        q=query.astype(np.float64);q/=np.linalg.norm(q)
        values=a@q
        assert set(rec["eligible_ids"])==set(ids) and not rec["rejected"]
        rank=sorted(zip(ids,values),key=lambda p:(-p[1],p[0]))
        assert [x[0] for x in rec["ranks"]["raw_scan"]]==[x[0] for x in rank]
        assert np.allclose([x[1] for x in rec["ranks"]["raw_scan"]],[x[1] for x in rank],rtol=0,atol=2e-15)
        dht_ids=set(rec["dht"]["top_episode_ids"])
        assert [x[0] for x in rec["ranks"]["dht_raw"]]==[x[0] for x in rank if x[0] in dht_ids]
        assert rec["target_blind"]
    return len(receipts)


def audit(data):
    assert set(data["dev_seeds"]).isdisjoint(data["reserve_seeds"])
    score_checks=0
    for r in data["development"]:score_checks+=check_scores(r,r["receipts"])
    for mode,c in data["calibration"].items():
        for trial in c["trials"]:
            stats={k:0 for k in ("correct","wrong","unknown","abstain")}
            for row in data["development"]:
                ids=row["eids"]
                for i,rec in enumerate(row["receipts"]):
                    eid=select(rec["ranks"][mode],trial["policy"])
                    k="abstain" if eid is None else "unknown" if i>=len(ids) else "correct" if eid==ids[i] else "wrong"
                    stats[k]+=1
            assert all(trial[k]==v for k,v in stats.items())
        feasible=[x for x in c["trials"] if not x["wrong"] and not x["unknown"]]
        assert c["best"]==max(feasible,key=lambda x:(x["correct"],x["policy"]["threshold"],x["policy"]["margin"]))
    total={};by_noise={};unique_writes={};known_bits={}
    for row in data["reserve"]:
        ids=row["eids"];n=len(ids);bank=np.asarray(row["bank"],dtype=bool)
        assert row["unscoped_native_equal"] and row["unique_target_codes"]==len({x.tobytes() for x in bank})
        anchors,_=inputs(row["seed"],row["load"],row["noise"])
        for i,w in enumerate(row["writes"]):
            assert ids[i]==w["eid"] and w["tick"]==w["writer_count"]==i+1
            assert data_sha256(torch.from_numpy(anchors[i]))==w["input_sha256"]
            unique_writes[(row["seed"],row["load"],w["eid"])]=w
        for mode,receipts in row["arms"].items():
            score_checks+=check_scores(row,receipts)
            result=total.setdefault(mode,{k:0 for k in ("correct","wrong","known_abstention","unknown_admitted","unknown_abstention","actual_ticks","candidate_hit")})
            group=by_noise.setdefault(str(row["noise"]),{}).setdefault(mode,{k:0 for k in ("correct","wrong","known_abstention","unknown_admitted","unknown_abstention","actual_ticks","candidate_hit")})
            correct_bits=known_bits.setdefault(mode,dict(correct=0,total=0,exact=0))
            policy=data["calibration"][mode]["best"]["policy"] if mode in data["calibration"] else None
            for i,rec in enumerate(receipts):
                eid=select(rec["ranks"][mode],policy) if policy is not None else None
                assert eid==rec["chosen_eid"] and rec["actual_ca3_sha256"]==rec["output_sha256"]
                expect=bank[ids.index(eid)].astype(int).tolist() if eid is not None else rec["native_bits"] if mode=="native" else rec["raw_bits"]
                assert expect==rec["returned_bits"]
                key=("known_abstention" if eid is None else "correct" if eid==ids[i] else "wrong") if i<n else ("unknown_abstention" if eid is None else "unknown_admitted")
                for target in (result,group):
                    target[key]+=1;target["actual_ticks"]+=1
                    target["candidate_hit"]+=int(i<n and ids[i] in rec["dht"]["top_episode_ids"])
                if i<n:
                    equal=np.asarray(expect,dtype=bool)==bank[i]
                    correct_bits["correct"]+=int(equal.sum());correct_bits["total"]+=len(equal);correct_bits["exact"]+=int(equal.all())
    for mode,stats in total.items():
        assert stats==data["aggregate"][mode]["identity"]
        bits=known_bits[mode];recorded=data["aggregate"][mode]["bits"]
        assert (bits["correct"],bits["total"],bits["exact"])==(recorded["correct_known_bits"],recorded["known_bits"],recorded["exact_known_patterns"])
        bits["accuracy"]=bits["correct"]/bits["total"]
    return dict(status="AUDITED_NATIVE_PREGRID_SENSORY_ANCHOR",source_sha256=data["source_sha256"],
        score_checks=score_checks,reserve_actual_writes=len(unique_writes),
        reserve_anchor_tensor_bytes=sum(x["anchor_bytes"] for x in unique_writes.values()),
        identity=total,known_bits=known_bits,by_noise=by_noise,G3_tested=False,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();result=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="by_noise"},indent=2))
if __name__=="__main__":main()
