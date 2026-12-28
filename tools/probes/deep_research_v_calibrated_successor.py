#!/usr/bin/env python3
"""V35 actual noisy native observations, disjoint reserve and regime-shift veto."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_successor_map import fixture
from ziwago.research.successor_map import fit_successor_map
from ziwago.research.algebraic_successor import fit_algebraic,propose_algebraic,verify_algebraic
from ziwago.research.calibrated_successor import fit_calibrated_sparse,propose_calibrated,verify_calibrated
from ziwago.research.native_revision import owner_sha256

REGIMES=("xor","noisy_fit","noisy_all","reserve_switch","majority")

@torch.no_grad()
def run(seed,regime,nfit=40,nreserve=20,ntest=6):
    n=nfit+nreserve
    owner,journal,tr,lineages=fixture(seed,regime,train=n,test=ntest,fit_count=nfit);before=owner_sha256(owner)
    base=fit_successor_map(owner,journal,train_lineages=lineages[:nfit],valid_at=0,known_at=1)
    reserve=fit_successor_map(owner,journal,train_lineages=lineages[nfit:],valid_at=0,known_at=1)
    strict=fit_algebraic(base);robust=fit_calibrated_sparse(base,reserve);rows=[]
    for t in tr[n:]:
        source=owner.verify(t["ecs"][0],dg=t["dgs"][0],ca3=t["qs"][0][None])["recalled_episode_ids"]
        common=dict(source_key=t["keys"][0],source_recalled=source)
        proposals={
            "strict":propose_algebraic(owner,journal,base,strict,expected_sha256=strict.sha256(),arm="sparse",**common),
            "calibrated":propose_calibrated(owner,journal,base,reserve,robust,expected_sha256=robust.sha256(),**common)}
        target=owner.verify(t["ecs"][1],dg=t["dgs"][1],ca3=t["qs"][1][None])["recalled_episode_ids"]
        truth=owner.episodic._binarize(t["qs"][1]).double().flatten()
        for arm,p in proposals.items():
            kw=dict(proposal=p,target_recalled=target,remaining_checks=1,**common)
            v=(verify_algebraic(owner,journal,base,strict,expected_sha256=strict.sha256(),arm="sparse",**kw) if arm=="strict" else
               verify_calibrated(owner,journal,base,reserve,robust,expected_sha256=robust.sha256(),**kw))
            if v["selected_episode_id"] is not None and v["selected_episode_id"]!=t["ids"][1]:raise RuntimeError("wrong native confirmation")
            f=p["feature"]
            rows.append(dict(seed=seed,regime=regime,arm=arm,trajectory=t["i"],proposed=f is not None,source_recalled=t["ids"][0] in source,
                        target_recalled=t["ids"][1] in target,exact=bool(f is not None and torch.equal(f,truth)),bit_accuracy=float((f==truth).double().mean()) if f is not None else None,
                        verification=v["status"],verified=v["selected_episode_id"]==t["ids"][1],selected=v["selected_episode_id"]))
    if owner_sha256(owner)!=before:raise RuntimeError("calibrated readout changed owner")
    return dict(seed=seed,regime=regime,residents=len(owner.episodic.episodes),fit_edges=len(base.edges),reserve_edges=len(reserve.edges),
                strict_valid=int(strict.sparse_valid.sum()),calibrated_valid=int(robust.candidate.sparse_valid.sum()),
                min_fit_correlation=float(robust.fit_correlations.min()),min_fit_gap=float(robust.fit_gaps.min()),min_reserve_accuracy=float(robust.validation_accuracy.min()),
                reserve_accuracy=robust.validation_accuracy.tolist(),rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seeds",type=int,nargs="+",default=[887,907,911]);p.add_argument("--regimes",nargs="+",default=list(REGIMES))
    p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True);runs=[];rows=[]
    for seed in a.seeds:
        for regime in a.regimes:
            r=run(seed,regime);rows.extend(r.pop("rows"));runs.append(r);print(seed,regime,r["strict_valid"],r["calibrated_valid"],flush=True)
            # Save each finished native owner, never lose checked results
            # because a later integration test refuses.
            (directory/"runs.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
            with (directory/"predictions.jsonl").open("w") as f:
                for row in rows:f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
    summary={}
    for regime in a.regimes:
        for arm in ("strict","calibrated"):
            rr=[r for r in rows if r["regime"]==regime and r["arm"]==arm]
            summary[f"{regime}:{arm}"]=dict(n=len(rr),proposed=sum(r["proposed"] for r in rr),exact=sum(r["exact"] for r in rr),
                verified=sum(r["verified"] for r in rr),source_recalled=sum(r["source_recalled"] for r in rr),target_recalled=sum(r["target_recalled"] for r in rr))
    (directory/"summary.json").write_text(json.dumps(dict(metrics=summary,runs=len(runs),residents=sum(r["residents"] for r in runs),
        fit_edges=sum(r["fit_edges"] for r in runs),reserve_edges=sum(r["reserve_edges"] for r in runs),release_permitted=False),indent=2)+"\n")
if __name__=="__main__":main()
