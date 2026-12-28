#!/usr/bin/env python3
"""Actual native same-coordinate foreign source refusal, issued history continuation."""
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_address_scan import source,paraphrase
from ziwago.research.native_continual import SequenceCase,score_closed_loop
from ziwago.research.scoped_teacher_session import ScopedTeacherSession
from ziwago.research.weighted_teacher_history import WeightedTeacherHistory,WeightedTeacherHistoryReader
from ziwago.app.data import TokenizedDialogPair
@torch.no_grad()
def run(path,seed,context,objects):
    def acquire(core,sess,facts,wave):
        pairs=[];cases=[]
        for j,(o,v) in enumerate(facts):
            p=source(context,o);q=core.encode_text(p);y=core.encode_text(v)
            if len(y)!=1 or y[0] in q:raise RuntimeError("answer leak")
            pairs.append(TokenizedDialogPair("native-scoped-issuer",q,y));cases.append(SequenceCase(f"{seed}:{wave}:{j}",f"{seed}:{o}",p,"old_train" if wave==1 else "new_train",tuple(y)+(core.eos_token_id,)))
        t=core.chemistry.tick;stat=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=["spiking","hippocampus"]);ticks=core.chemistry.tick-t
        core.life.hippo.theta.configure("token",3.);caps=[];rec=[]
        for c in cases:
            z,r=sess.capture(core,c);caps.append(z);rec.append(r)
        return caps,dict(training_ticks=ticks,teacher_ticks=sum(r["cost"]["physical_acquisition_ticks"] for r in rec))
    original=list(zip(objects,("red","blue","green","black")));corrected=list(zip(objects[:2],("white","gold")))
    with tempfile.TemporaryDirectory(prefix="lane-foreign-source-") as directory:
        foreign=construct(path,seed,Path(directory),False)
        try:
            foreign.episodic_token_evidence_enabled=True;foreign_session=ScopedTeacherSession(foreign,f"foreign:{seed}");z,fc=acquire(foreign,foreign_session,original,1);foreign_receipt=z[0];foreign_coord=foreign_session.ledger.coordinates
        finally:foreign.close()
    with tempfile.TemporaryDirectory(prefix="lane-primary-source-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            core.episodic_token_evidence_enabled=True;sess=ScopedTeacherSession(core,f"primary:{seed}");h=WeightedTeacherHistory(owner_scope_sha256=sess.scope);old,c1=acquire(core,sess,original,1)
            if sess.ledger.coordinates!=foreign_coord:raise RuntimeError("same-coordinate control required")
            state=sess.ledger.sha256()
            try:sess.revise(core,add=(foreign_receipt,),expected_sha256=state)
            except ValueError:pass
            else:raise RuntimeError("foreign same-coordinate source accepted")
            if sess.ledger.sha256()!=state:raise RuntimeError("foreign rejection non-atomic")
            a=sess.revise(core,add=tuple(old),expected_sha256=state);h.append(sess.ledger);s1=sess.ledger.sha256()
            new,c2=acquire(core,sess,corrected,2);b=sess.revise(core,add=tuple(new),expected_sha256=sess.ledger.sha256());h.append(sess.ledger);s2=sess.ledger.sha256()
            rem=tuple((z.capture.case_id,z.original_receipt) for z in old[:2]);c=sess.revise(core,retract=rem,expected_sha256=sess.ledger.sha256());h.append(sess.ledger);s3=sess.ledger.sha256()
            blob=h.pack();digest=hashlib.sha256(blob).hexdigest();r=WeightedTeacherHistoryReader(blob,sess.ledger.vocab,sess.ledger.coordinates,digest,expected_owner_scope_sha256=sess.scope)
            # Restore original same-owner issuance rows then replay exact actual
            # captured source append/retract, not a target-assisted query.
            sess.resume(core,r.restore(0));q=sess.revise(core,add=tuple(new),expected_sha256=sess.ledger.sha256())
            if sess.ledger.sha256()!=s2 or not torch.equal(q.values,b.values) or not torch.equal(q.common,b.common):raise RuntimeError("scoped issued append mismatch")
            q=sess.revise(core,retract=rem,expected_sha256=sess.ledger.sha256())
            if sess.ledger.sha256()!=s3 or not torch.equal(q.values,c.values) or not torch.equal(q.common,c.common):raise RuntimeError("scoped issued retract mismatch")
            loop=core.spiking_language_loop;oldw=loop.w_projector.detach().clone();loop.w_projector.copy_(q.materialize());cases=[]
            for j,(o,v) in enumerate(corrected+original[2:]):
                cases.append(SequenceCase(f"{seed}:test:{j}",f"{seed}:test:{j}",paraphrase(context,o),"old_holdout",tuple(core.encode_text(v))+(core.eos_token_id,)))
            try:rep=score_closed_loop(core,tuple(cases),max_tokens=3)
            finally:loop.w_projector.copy_(oldw)
            return dict(seed=seed,context=context,same_coordinates=True,foreign_scope=foreign_receipt.scope,primary_manifest=sess.manifest(),foreign_cost=fc,old_cost=c1,new_cost=c2,foreign_receipt_refused=True,exact_future_append=True,exact_original_retract=True,history_bytes=len(blob),actual_raw=rep,release_permitted=False)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--family",type=int,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets)
    seed,context,objects=((4583,"library",("book","desk","lamp","shelf")),(4589,"kitchen",("pan","pot","knife","bowl")))[a.family]
    r=run(a.assets,seed,context,objects);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    s={k:v for k,v in r.items() if k!="actual_raw"};s["actual_raw"]={"n":len(r["actual_raw"]["rows"]),"exact":r["actual_raw"]["exact"],"ticks":r["actual_raw"]["physical_ticks"]};(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
