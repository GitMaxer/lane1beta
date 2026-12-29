"""RFC13 independent autonomous compact refit control.
Train a structural atlas or load pinned one from source audit, then use a new
unlabelled phase stream. The phase name is evaluator metadata only.
No reversed-law model or regime flag is provided to the plastic controller.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_atlas import PairSchema,fit_atlas,restore_atlas
from semantic_atlas_audit import role_train,generate,SEEDS
from atlas_adaptation import AtlasPortfolio,CompactAtlasPlasticity,restore_compact_plasticity


def run(seed,atlas_dir):
    bank=role_train(seed);schema=PairSchema(tuple(sorted(bank.role_ids)),.01)
    path=Path(atlas_dir)/f"atlas-{seed}.json";blob=path.read_bytes();env=json.loads(blob)
    model=restore_atlas(blob,expected_digest=env["sha256"],role_snapshot=bank.digest())
    assert model.schema==schema and model.promoted
    p=AtlasPortfolio(model);plastic=CompactAtlasPlasticity(p)
    blob,digest=plastic.checkpoint();replica=restore_compact_plasticity(blob,expected_digest=digest,role_snapshot=bank.digest())
    records=[];restores=buffer_restores=0
    # Fresh held-out identities, all composed pattern not seen in initial
    # training. First hidden reversal requires a genuinely new operator.
    for i,(phase,count) in enumerate((("original",12),("unseen_reversal",20),("return_original",12),("return_reversal",12))):
        rows,worlds,_=generate(seed*100+80+i,"autonomous-"+phase,count,bank,schema,heldout=True,
                               shift=phase in ("unseen_reversal","return_reversal"))
        by={x.binding.event:x.future for x in rows}
        for store,bindings in worlds:
            if not bindings:continue
            t=plastic.issue(store,bindings)
            t2=replica.issue(store,bindings)
            assert t.active==t2.active and np.array_equal(t.codes,t2.codes)
            assert all(np.array_equal(a,b) for a,b in zip(t.predictions,t2.predictions))
            actual={e:by[e] for e in t.events}
            rec=plastic.observe(t,actual);assert rec==replica.observe(t2,actual)
            rec["phase"]=phase;records.append(rec)
            if len(records)%4==0:
                blob,digest=plastic.checkpoint();assert replica.checkpoint()==(blob,digest)
                buffer_restores+=int(bool(plastic.failed));restores+=1
                replica=restore_compact_plasticity(blob,expected_digest=digest,role_snapshot=bank.digest())
                assert replica.checkpoint()==(blob,digest)
    # Report coverage and loss for active outputs, plus a fixed null fallback
    # on abstained worlds (not an artificially zero-loss abstention).
    covered=[r for r in records if r["issued"] is not None]
    fixed=float(np.mean([r["losses"][0] for r in records]))
    fallback=float(np.mean([r["losses"][r["issued"]] if r["issued"] is not None else r["nulls"][0] for r in records]))
    return dict(seed=seed,worlds=len(records),covered=len(covered),abstained=len(records)-len(covered),
                proposals=plastic.proposals,births=plastic.births,experts=len(p.models),
                fixed_original_mse=fixed,active_or_null_fallback_mse=fallback,
                covered_mse=float(np.mean([r["losses"][r["issued"]] for r in covered])),
                same_covered_fixed_mse=float(np.mean([r["losses"][0] for r in covered])),
                pair_products=sum(r["pair_products"] for r in records),records=records,
                exact_restores=restores,nonempty_buffer_restores=buffer_restores,checkpoint_bytes=len(blob),
                checkpoint_sha256=digest,checkpoint=json.loads(blob))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--atlas-dir",required=True);p.add_argument("--checkpoint-dir");a=p.parse_args()
    ts=[run(s,a.atlas_dir) for s in SEEDS]
    # Exercise context birth and re-entry; no claim of generalization to real
    # language or statistically significant causal performance.
    assert all(t["births"]>=1 and t["proposals"]>=1 and t["nonempty_buffer_restores"]>0 for t in ts)
    if a.checkpoint_dir:
        from semantic_atlas import _json
        d=Path(a.checkpoint_dir);d.mkdir(parents=True,exist_ok=True)
        for t in ts:(d/f"plasticity-{t['seed']}.json").write_bytes(_json(t["checkpoint"]))
    Path(a.out).write_text(json.dumps(dict(schema="rfc13-plasticity-v1",trials=ts),indent=2,allow_nan=False))
    print(json.dumps([{k:v for k,v in t.items() if k not in ("records","checkpoint")} for t in ts],indent=2))
