#!/usr/bin/env python3
"""Actual native scoped source history and future original-row continuation."""
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import source,paraphrase
from ziwago.research.native_continual import SequenceCase,feature_coordinates,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.weighted_teacher_ledger import WeightedTeacherLedger,receipt
from ziwago.research.weighted_teacher_history import WeightedTeacherHistory,WeightedTeacherHistoryReader
from ziwago.research.weighted_teacher_archive import pack
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed,context,objects):
    with tempfile.TemporaryDirectory(prefix="lane-scoped-history-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;scope=data_sha256(core.export_runtime_state());original=list(zip(objects,("red","blue","green","black")));corrected=list(zip(objects[:2],("white","gold")))
            def acquire(facts,wave):
                pairs=[];cases=[]
                for j,(o,v) in enumerate(facts):
                    p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
                    if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
                    pairs.append(TokenizedDialogPair("native-scoped-history",q,y));cases.append(SequenceCase(f"{seed}:{wave}:{j}",f"{seed}:{o}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,)))
                t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-t
                core.life.hippo.theta.configure("token",3.);caps=[];rec=[]
                for c in cases:
                    x,r=capture_teacher_positions(core,c);rec.append(r)
                    if not len(x.features):raise RuntimeError("missing actual teacher")
                    w=torch.where(x.targets==core.eos_token_id,.25,1.).double();caps.append((x,w,receipt(x,w)))
                return caps,dict(training_ticks=ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec),updates=stat["spiking_token_updates"])
            old,c1=acquire(original,1);loop=core.spiking_language_loop;vocab=tuple(loop.token_ids);coords=feature_coordinates(loop)
            ledger=WeightedTeacherLedger(vocab,coords,loop.d_features,ridge=.01);hist=WeightedTeacherHistory(owner_scope_sha256=scope)
            a=ledger.revise(add=tuple(old),expected_sha256=ledger.sha256());hist.append(ledger);s1=ledger.sha256();b1=len(pack(ledger))
            new,c2=acquire(corrected,2);b=ledger.revise(add=tuple(new),expected_sha256=ledger.sha256());hist.append(ledger);s2=ledger.sha256();b2=len(pack(ledger))
            removed=tuple((x.case_id,d) for x,w,d in old[:2]);c=ledger.revise(retract=removed,expected_sha256=ledger.sha256());hist.append(ledger);s3=ledger.sha256();b3=len(pack(ledger))
            blob=hist.pack();digest=hashlib.sha256(blob).hexdigest();r=WeightedTeacherHistoryReader(blob,vocab,coords,digest,expected_owner_scope_sha256=scope)
            for wrong in (None,"0"*64):
                try:WeightedTeacherHistoryReader(blob,vocab,coords,digest,expected_owner_scope_sha256=wrong)
                except ValueError:pass
                else:raise RuntimeError("wrong owner scope admitted")
            resumed=r.restore(0)
            if resumed.sha256()!=s1:raise RuntimeError("initial snapshot drift")
            q=resumed.revise(add=tuple(new),expected_sha256=resumed.sha256())
            if resumed.sha256()!=s2 or not torch.equal(q.values,b.values) or not torch.equal(q.common,b.common):raise RuntimeError("actual future append drift")
            q=resumed.revise(retract=removed,expected_sha256=resumed.sha256())
            if resumed.sha256()!=s3 or not torch.equal(q.values,c.values) or not torch.equal(q.common,c.common):raise RuntimeError("actual original retraction drift")
            final=r.restore(2)
            if final.sha256()!=resumed.sha256() or not torch.equal(final.solve().values,q.values):raise RuntimeError("actual scoped terminal restore drift")
            oldw=loop.w_projector.detach().clone();loop.w_projector.copy_(q.materialize());cases=[]
            for j,(o,v) in enumerate(corrected+original[2:]):
                p=paraphrase(context,o);target=tuple(core.encode_text(v))+(core.eos_token_id,)
                cases.append(SequenceCase(f"{seed}:test:{j}",f"{seed}:test:{j}",p,"old_holdout",target))
            try:report=score_closed_loop(core,tuple(cases),max_tokens=3)
            finally:loop.w_projector.copy_(oldw)
            return dict(seed=seed,context=context,owner_scope_sha256=scope,old_cost=c1,new_cost=c2,original_snapshot_sha256=[s1,s2,s3],history_bytes=len(blob),dense_snapshot_bytes=b1+b2+b3,unique_sources=len(hist.rows),exact_future_append=True,exact_original_retract=True,wrong_scope_refusals=2,actual_raw=report,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);r=run(a.assets,4561,"cafe",("cup","plate","spoon","fork"));d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k!="actual_raw"};s["actual_raw"]={"n":len(r["actual_raw"]["rows"]),"exact":r["actual_raw"]["exact"],"ticks":r["actual_raw"]["physical_ticks"]};(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
