"""FIT actor×activity blocked sparse selection vs exact actor-only prior.

Same candidate grid, exact observed inputs, independent CAL/HELD actor
shards. Both source prediction families committed before held target
audit. Five actor folds preserve original maximum rank6 support (eight
training actors); three activity folds, 15 intersections; each FIT row
exactly once validation on both held axes.
"""
from __future__ import annotations

import argparse,json,lzma
from hashlib import sha256
from pathlib import Path
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .benchmark_sparse_downstream import prepare,evaluate,summarize,BLOCKS
from .blocked_sparse_cv import fit_blocked_sparse_family
from .sparse_observed_map import choose_sparse_control

def add_dense_max(public,f,arms,commit):
    dense={r:choose_sparse_control(f,len(BLOCKS),r,method="best")for r in (1,2,3,4,6)}
    digest=sha256(commit.encode());hx=public["held_x"];cx=public["cal2_x"]
    for n,r,budget,info in arms:
        candidates=[m for m in dense.values()if m.map_bytes<=budget]
        if not candidates:continue
        m=max(candidates,key=lambda v:(v.model.effective_rank,-v.fit_score.loss))
        idx=list(m.selected_coordinates);ho=m.overlap(m.selected_coordinates,hx[:,idx]);co=m.overlap(m.selected_coordinates,cx[:,idx])
        hd=m.diagnostic_full(m.selected_coordinates,hx[:,idx]);cd=m.diagnostic_full(m.selected_coordinates,cx[:,idx])
        info.append(dict(name="dense_budget_max_rank",map=m,held_overlap=ho,cal_overlap=co,held_diag=hd,cal_diag=cd,
                         map_bytes=m.map_bytes,source_coordinates=len(idx),same_budget=True))
        digest.update(str((n,r,"dense_budget_max_rank")).encode());digest.update(m.digest.encode())
        digest.update(ho.tobytes());digest.update(hd.tobytes())
    return digest.hexdigest()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.shards/"manifest.json").read_bytes());prior=json.loads(lzma.decompress(a.prior.read_bytes()))
    if manifest["version"]!="goa.sparse-downstream-shards.v1"or manifest["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned manifest")
    rows=[];families=[];old_checks=0
    lookup={(x["seed"],x["device"]):x for x in prior["families"]}
    old_key=lambda x:(x["seed"],x["device"],x["activity"],x["scope"],x["blocks"],x["rank"],x["arm"])
    old_rows={old_key(x):x for x in prior["rows"]}
    fields=("status","source_coordinates","selected_blocks","selected_coordinates","actual_rank","unknown_target_rank",
            "map_bytes","sparse_budget","same_budget","fit_rows","fit_groups","cal_rows","held_rows","fit_score",
            "fit_fraction","cal_max","cal_coverage","cal_gain","served","correct","held_projected_rms",
            "held_coverage","diagnostic_full_rms")
    for meta in manifest["cases"]:
        pp=a.shards/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("source shard SHA")
        with np.load(pp,allow_pickle=False)as z:public={k:z[k]for k in z.files}
        old,old_arms,old_commit,old_ms=prepare(public,meta)
        assert old_commit==lookup[meta["seed"],meta["source"]]["source_prediction_commitment"]
        seen=[]
        def builder(X,Y,g):
            b=fit_blocked_sparse_family(X,Y,g,public["fit2_act"],BLOCKS,sizes=(1,2,3),ranks=(1,2,3,4,6),
                                        seed=meta["seed"]+100003,actor_folds=5,activity_folds=3)
            seen.append(b);return b.family
        new,new_arms,new_commit,new_ms=prepare(public,meta,family_builder=builder)
        blocked=seen[0];assert set(old.scores)==set(new.scores)
        old_commit=add_dense_max(public,old,old_arms,old_commit)
        new_commit=add_dense_max(public,new,new_arms,new_commit)
        commit=sha256((old_commit+new_commit).encode()).hexdigest()
        # Both candidate-family predictions committed before audit.
        ap=a.shards/meta["audit"]
        if file_hash(ap)!=meta["audit_sha"]:raise ValueError("target audit SHA")
        with np.load(ap,allow_pickle=False)as z:audit={k:z[k]for k in z.files}
        for name,f,arms,ms in (("actor_only",old,old_arms,old_ms),("actor_activity_blocked",new,new_arms,new_ms)):
            rr=evaluate(public,audit,meta,f,arms,commit,ms)
            for x in rr:
                x["selection"]=name
                if name=="actor_only"and old_key(x)in old_rows:
                    before=old_rows[old_key(x)]
                    for field in fields:assert json.dumps(x[field],sort_keys=True)==json.dumps(before[field],sort_keys=True),(old_key(x),field)
                    old_checks+=1
            rows.extend(rr)
        families.append(dict(seed=meta["seed"],device=meta["source"],fit_rows=len(public["fit2_g"]),
            candidate_scores=blocked.candidate_count,actor_only_folds=len(set(public["fit2_g"])),
            blocked_folds=len(blocked.folds),evaluated_rows=blocked.evaluated_rows,
            excluded_axis_rows=blocked.excluded_axis_rows,min_training_groups=blocked.min_training_groups,
            min_training_activities=blocked.min_training_activities,actor_only_fit_ms=old_ms,blocked_fit_ms=new_ms,
            source_prediction_commitment=commit,folds=[dict(actors=f.held_actors,activities=f.held_activities,
              train=len(f.train_indices),validation=len(f.validation_indices))for f in blocked.folds],
            old_scores=[dict(blocks=s.blocks,rank=s.requested_rank,fraction=s.fraction,loss=s.loss,group_losses=s.group_losses)
                        for s in old.scores.values()],
            blocked_scores=[dict(blocks=s.blocks,rank=s.requested_rank,fraction=s.fraction,loss=s.loss,group_losses=s.group_losses)
                            for s in new.scores.values()]))
        print(f'{meta["seed"]} {meta["source"]} actor×activity blocked committed then audited',file=__import__("sys").stderr,flush=True)
    assert old_checks==len(prior["rows"])
    summary=[]
    for mode in ("actor_only","actor_activity_blocked"):
        summary.extend(dict(**s,selection=mode)for s in summarize([x for x in rows if x["selection"]==mode]))
    print(json.dumps(dict(version="goa.blocked-sparse-cv.v1",descriptor_sha=DESCRIPTOR_SHA,
        prior_exact_rows=old_checks,families=families,rows=rows,summary=summary),
        sort_keys=True,indent=2,allow_nan=False))
