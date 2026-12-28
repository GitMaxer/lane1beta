#!/usr/bin/env python3
"""V66 actual native BPE authenticated receipt revision and rank compaction."""
from __future__ import annotations
import argparse,json,sys,tempfile
from dataclasses import replace
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.compact_projector import advance_compact_projector
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-public-rank-revision-") as directory:
        core=construct(path,seed,Path(directory),False)
        try:
            loop=core.spiking_language_loop;cases,pairs=inventory(core,seed);codec=verify_codec(core,path,cases)
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps={};receipts=[]
            for stage in ("old","new"):
                captures=[]
                for c in cases[stage][0]:
                    cap,r=capture_teacher_positions(core,c);captures.append(cap)
                    receipts.append(dict(stage=stage,case=c.case_id,eventful=len(cap.features),eventless=cap.eventless_positions,physical_acquisition_ticks=r["cost"]["physical_acquisition_ticks"],feature_sha256=data_sha256(cap.features),targets=cap.targets.tolist()))
                caps[stage]=tuple(captures)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("teacher rollback mismatch")
            rev=SubspaceRevision(loop);old_w,_=rev.advance(loop,caps["old"],expected_sha256=rev.sha256())
            old_ridge=compute_projector_proposal(loop,caps["old"])["candidate"]
            old_stats=rev.basis.report();state=rev.sha256()
            # Exact original bytes must match; mutated capture atomic refusal.
            changed=replace(caps["old"][0],features=caps["old"][0].features.clone()*1.01)
            try:rev.advance(loop,[],retract=[changed],expected_sha256=state)
            except ValueError:pass
            else:raise RuntimeError("altered original receipt admitted")
            if rev.sha256()!=state:raise RuntimeError("failed revision changed state")
            removed=caps["old"][:4];active=caps["old"][4:]+caps["new"]
            candidate,comp=rev.advance(loop,caps["new"],retract=removed,expected_sha256=state,compact=True)
            ridge=compute_projector_proposal(loop,active)["candidate"]
            compact_status="completed"
            try:
                first=advance_compact_projector(loop,caps["old"])
                revised=advance_compact_projector(loop,caps["new"],prior=first["state"],expected_prior_sha256=first["state_sha256"],retract=removed)
                compact_error=float((revised["candidate"]-ridge).abs().max())
            except (ValueError,RuntimeError) as err:compact_status=str(err);compact_error=None
            stats=rev.basis.report();g={}
            for arm,w in (("clean_rebuild",ridge),("revision",candidate)):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                g[arm]={d:score_closed_loop(core,cases[d][1],max_tokens=4) for d in ("old","new")}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,codec=codec,receipts=receipts,old_stats=old_stats,revised_stats=stats,compression=comp,old_max_abs=float((old_w-old_ridge).abs().max()),revised_max_abs=float((candidate-ridge).abs().max()),revised_bit_exact=torch.equal(candidate,ridge),compact_status=compact_status,compact_error=compact_error,removed=[c.case_id for c in removed],active=[c.case_id for c in active],reports=g,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1511);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);r=run(a.assets,a.seed)
    (d/"raw.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    summary={k:r[k] for k in ("seed","old_stats","revised_stats","compression","old_max_abs","revised_max_abs","revised_bit_exact","compact_status","compact_error","removed","active")}
    summary["teacher_actual_ticks"]=sum(x["physical_acquisition_ticks"] for x in r["receipts"])
    summary["teacher_eventful"]=sum(x["eventful"] for x in r["receipts"])
    summary["metrics"]={a:{d:{k:g[k] for k in ("cases","exact","first_correct","learned_eos","eventless","physical_ticks")} for d,g in rr.items()} for a,rr in r["reports"].items()}
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
