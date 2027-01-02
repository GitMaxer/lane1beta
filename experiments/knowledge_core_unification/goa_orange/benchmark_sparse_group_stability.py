"""Source-group stable sparse subset selection, same FIT and HELD controls."""
from __future__ import annotations

import argparse,json,lzma
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .benchmark_sparse_downstream import prepare,evaluate,summarize,BLOCKS
from .sparse_group_stability import POLICIES,select_stable_sparse
from .sparse_observed_map import choose_sparse_control

def add_stability(public,meta,f,arms,original_commit):
    digest=sha256(original_commit.encode());decisions=[];hx=public["held_x"];cx=public["cal2_x"]
    dense={r:choose_sparse_control(f,len(BLOCKS),r,method="best")for r in (1,2,3,4,6)}
    for n,r,budget,info in arms:
        def add(name,m):
            idx=list(m.selected_coordinates)
            ho=m.overlap(m.selected_coordinates,hx[:,idx]);co=m.overlap(m.selected_coordinates,cx[:,idx])
            hd=m.diagnostic_full(m.selected_coordinates,hx[:,idx]);cd=m.diagnostic_full(m.selected_coordinates,cx[:,idx])
            info.append(dict(name=name,map=m,held_overlap=ho,cal_overlap=co,held_diag=hd,cal_diag=cd,
                             map_bytes=m.map_bytes,source_coordinates=len(idx),same_budget=m.map_bytes<=budget))
            digest.update(str((n,r,name)).encode());digest.update(m.digest.encode())
            digest.update(np.asarray(ho,dtype="<f8").tobytes());digest.update(np.asarray(hd,dtype="<f8").tobytes())
        eligible=f.candidates(n,r);groups=tuple(map(int,sorted(set(f.groups))))
        for policy in POLICIES:
            t0=perf_counter();d=select_stable_sparse(eligible,groups,policy=policy);select_ms=1000*(perf_counter()-t0)
            t0=perf_counter();m=f.build(d.selected);build_ms=1000*(perf_counter()-t0)
            assert m.map_bytes==budget and m.model.effective_rank==r
            add(policy,m);digest.update(d.digest.encode())
            # No-source strong control in the same learned target basis.
            z=(-m.model.origin)@m.model.Q.T
            ho=np.broadcast_to(z,(len(hx),len(z)));co=np.broadcast_to(z,(len(cx),len(z)))
            hd=(ho@m.model.Q+m.model.origin)*m.target_scale+m.target_mean
            cd=(co@m.model.Q+m.model.origin)*m.target_scale+m.target_mean
            mem=m.model.Q.nbytes+m.model.origin.nbytes+m.target_mean.nbytes+m.target_scale.nbytes
            info.append(dict(name="mean_basis_"+policy,map=m,held_overlap=ho,cal_overlap=co,held_diag=hd,cal_diag=cd,
                             map_bytes=mem,source_coordinates=0,same_budget=mem<=budget))
            digest.update(str((n,r,"mean_basis_"+policy)).encode());digest.update(np.asarray(hd,dtype="<f8").tobytes())
            decisions.append(dict(seed=meta["seed"],device=meta["source"],blocks=n,rank=r,policy=policy,
                original_blocks=d.original.blocks,selected_blocks=d.selected.blocks,changed=d.selected.blocks!=d.original.blocks,
                original_mean=d.original.loss,selected_mean=d.selected.loss,one_se_threshold=d.one_se_threshold,
                original_se=d.original.loss_se,selected_se=d.selected.loss_se,original_fraction=d.original.fraction,
                selected_fraction=d.selected.fraction,eligible_blocks=d.eligible_blocks,
                original_group_losses=d.original.group_losses,selected_group_losses=d.selected.group_losses,
                original_worst=d.original_worst_group_loss,selected_worst=d.selected_worst_group_loss,
                original_regret=d.original_worst_regret,selected_regret=d.selected_worst_regret,
                original_consensus=d.original_consensus,selected_consensus=d.selected_consensus,
                leave_score_group_winners=d.leave_score_group_winners,fit_groups=d.fit_groups,
                map_digest=m.digest,decision_digest=d.digest,selection_ms=select_ms,final_build_ms=build_ms))
        affordable=[m for m in dense.values()if m.map_bytes<=budget]
        if affordable:
            m=max(affordable,key=lambda v:(v.model.effective_rank,-v.fit_score.loss))
            add("dense_budget_max_rank",m)
    return digest.hexdigest(),decisions

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.shards/"manifest.json").read_bytes());prior=json.loads(lzma.decompress(a.prior.read_bytes()))
    if manifest["version"]!="goa.sparse-downstream-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];decisions=[]
    old_families={(x["seed"],x["device"]):x for x in prior["families"]}
    old_key=lambda x:(x["seed"],x["device"],x["activity"],x["scope"],x["blocks"],x["rank"],x["arm"])
    old_lookup={old_key(x):x for x in prior["rows"]};old_checks=0
    exact_fields=("status","source_coordinates","selected_blocks","selected_coordinates","actual_rank","unknown_target_rank",
                  "map_bytes","sparse_budget","same_budget","fit_rows","fit_groups","cal_rows","held_rows","fit_score",
                  "fit_fraction","cal_max","cal_coverage","cal_gain","served","correct","held_projected_rms",
                  "held_coverage","diagnostic_full_rms")
    for meta in manifest["cases"]:
        pp=a.shards/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("source shard SHA")
        with np.load(pp,allow_pickle=False)as z:public={k:z[k]for k in z.files}
        f,arms,original_commit,ms=prepare(public,meta)
        assert original_commit==old_families[meta["seed"],meta["source"]]["source_prediction_commitment"]
        commit,dd=add_stability(public,meta,f,arms,original_commit);decisions.extend(dd)
        ap=a.shards/meta["audit"]
        if file_hash(ap)!=meta["audit_sha"]:raise ValueError("held target audit SHA")
        with np.load(ap,allow_pickle=False)as z:audit={k:z[k]for k in z.files}
        rr=evaluate(public,audit,meta,f,arms,commit,ms)
        for x in rr:
            k=old_key(x)
            if k in old_lookup:
                for field in exact_fields:assert json.dumps(x[field],sort_keys=True)==json.dumps(old_lookup[k][field],sort_keys=True),(k,field,x[field],old_lookup[k][field])
                old_checks+=1
        rows.extend(rr);print(f'{meta["seed"]} {meta["source"]} stability predictions committed, original exact',file=__import__("sys").stderr,flush=True)
    assert old_checks==len(prior["rows"])
    print(json.dumps(dict(version="goa.sparse-group-stability.v1",descriptor_sha=DESCRIPTOR_SHA,
        prior_exact_rows=old_checks,decisions=decisions,rows=rows,summary=summarize(rows)),sort_keys=True,indent=2,allow_nan=False))
