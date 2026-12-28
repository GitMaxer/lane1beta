#!/usr/bin/env python3
"""V26 native observed successor, sparse multiplicative vs exact GF2."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_successor_map import fixture
from ziwago.research.successor_map import fit_successor_map,predict_successor,verify_successor
from ziwago.research.algebraic_successor import fit_algebraic,propose_algebraic,verify_algebraic
from ziwago.research.native_revision import owner_sha256

ARMS=("ridge","coordinate","sparse","gf2")


def run(seed,regime,n_train,n_test):
    d,j,tr,train=fixture(seed,regime,train=n_train,test=n_test);before=owner_sha256(d)
    base=fit_successor_map(d,j,train_lineages=train,valid_at=0,known_at=1)
    m=fit_algebraic(base);sha=m.sha256();bsha=base.sha256();rows=[]
    for t in tr[n_train:]:
        source=d.verify(t["ecs"][0],dg=t["dgs"][0],ca3=t["qs"][0][None])["recalled_episode_ids"]
        common=dict(source_key=t["keys"][0],source_recalled=source)
        proposals={}
        for arm in ARMS:
            if arm in ("ridge","coordinate"):
                proposals[arm]=predict_successor(d,j,base,expected_model_sha256=bsha,arm="ridge" if arm=="ridge" else "signed_coordinate",**common)
            else:proposals[arm]=propose_algebraic(d,j,base,m,expected_sha256=sha,arm=arm,**common)
        target=d.verify(t["ecs"][1],dg=t["dgs"][1],ca3=t["qs"][1][None])["recalled_episode_ids"]
        truth=d.episodic._binarize(t["qs"][1]).double().flatten()
        for arm,p in proposals.items():
            kw=dict(proposal=p,target_recalled=target,remaining_checks=1,**common)
            if arm in ("ridge","coordinate"):r=verify_successor(d,j,base,expected_model_sha256=bsha,arm="ridge" if arm=="ridge" else "signed_coordinate",**kw)
            else:r=verify_algebraic(d,j,base,m,expected_sha256=sha,arm=arm,**kw)
            if r["selected_episode_id"] is not None and r["selected_episode_id"]!=t["ids"][1]:
                raise RuntimeError("wrong observed successor verified")
            f=p["feature"]
            rows.append(dict(seed=seed,regime=regime,train=n_train,trajectory=t["i"],arm=arm,
                             source_recalled=t["ids"][0] in source,target_recalled=t["ids"][1] in target,
                             native_source_ids=source,native_target_ids=target,
                             selected_id=r["selected_episode_id"],verified=r["selected_episode_id"]==t["ids"][1],
                             proposal_status=p["status"],verification_status=r["status"],
                             bit_accuracy=float((f==truth).double().mean()) if f is not None else None,
                             exact=bool(f is not None and torch.equal(f,truth)),sparse_valid_coords=int(m.sparse_valid.sum()),gf2_rank=m.rank))
    if owner_sha256(d)!=before:raise RuntimeError("algebraic proposal changed native owner")
    return dict(seed=seed,regime=regime,train=n_train,native_residents=len(d.episodic.episodes),
                training_edges=len(base.edges),sparse_valid_coords=int(m.sparse_valid.sum()),gf2_rank=m.rank,
                gf2_inconsistent=m.inconsistent,model_sha256=sha,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[683,691,701]);p.add_argument("--train",type=int,nargs="+",default=[40,75]);p.add_argument("--test",type=int,default=6)
    p.add_argument("--regimes",nargs="+",default=["permutation","xor","mixed","degree3","switch"])
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    if not all(2<=n<=80 for n in a.train) or not 1<=a.test<=16:p.error("bounded train/test")
    torch.set_num_threads(1);rows=[];runs=[]
    for s in a.seeds:
        for n in a.train:
            for regime in a.regimes:
                r=run(s,regime,n,a.test);rows.extend(r.pop("rows"));runs.append(r);print(s,n,regime,r["sparse_valid_coords"],r["gf2_rank"],flush=True)
    summary={}
    for n in a.train:
        for regime in a.regimes:
            for arm in ARMS:
                rr=[r for r in rows if r["train"]==n and r["regime"]==regime and r["arm"]==arm]
                if not rr:continue
                pred=[r for r in rr if r["bit_accuracy"] is not None]
                summary[f"{n}:{regime}:{arm}"]=dict(n=len(rr),proposed=len(pred),exact=sum(r["exact"] for r in rr),
                    verified=sum(r["verified"] for r in rr),source_recalled=sum(r["source_recalled"] for r in rr),
                    target_recalled=sum(r["target_recalled"] for r in rr),
                    mean_bit_accuracy=sum(r["bit_accuracy"] for r in pred)/len(pred) if pred else None)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"summary.json").write_text(json.dumps(dict(runs=runs,metrics=summary,release_permitted=False),indent=2,allow_nan=False)+"\n")
    with (d/"predictions.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
