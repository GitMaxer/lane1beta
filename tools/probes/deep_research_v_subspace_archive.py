#!/usr/bin/env python3
"""V80 cross-process actual native public BPE subspace archive/retraction."""
from __future__ import annotations
import argparse,json,sys,tempfile,subprocess
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.research.subspace_revision import SubspaceRevision
from ziwago.research.subspace_archive import encode,decode
from ziwago.organism.trainer_handoff import data_sha256

def acquire(core,cases):
    out=[];rows=[]
    for c in cases:
        cap,r=capture_teacher_positions(core,c);out.append(cap)
        rows.append(dict(case=c.case_id,feature_sha256=data_sha256(cap.features),prefill_sha256=cap.prefill_sha256,receipt_sha256=data_sha256(vars(cap)),actual_ticks=r["cost"]["physical_acquisition_ticks"]))
    return tuple(out),rows

@torch.no_grad()
def create(path,seed,d):
    with tempfile.TemporaryDirectory(prefix="lane-archive-create-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);codec=verify_codec(core,path,cases)
            base=data_sha256(core.export_runtime_state());caps,rows=acquire(core,cases["old"][0])
            rev=SubspaceRevision(loop);w,_=rev.advance(loop,caps,expected_sha256=rev.sha256())
            if not torch.equal(w,compute_projector_proposal(loop,caps)["candidate"]):raise RuntimeError("initial native ridge parity failed")
            raw,h=encode(rev);(d/"initial.lane-subspace").write_bytes(raw)
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("initial owner changed")
            return dict(seed=seed,archive_sha256=h,archive_bytes=len(raw),logical_sha256=rev.sha256(),native_weight_sha256=data_sha256(w),codec=codec,receipts=rows,stats=rev.basis.report())
        finally:core.close()
@torch.no_grad()
def resume(path,seed,d,expected):
    with tempfile.TemporaryDirectory(prefix="lane-archive-resume-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);initial=core.export_runtime_state();base=data_sha256(initial)
            raw=(d/"initial.lane-subspace").read_bytes();rev=decode(loop,raw,expected_sha256=expected)
            restored=rev.basis.solve().to(loop.w_projector);logical=rev.sha256();old,rows1=acquire(core,cases["old"][0]);new,rows2=acquire(core,cases["new"][0])
            if not torch.equal(restored,compute_projector_proposal(loop,old)["candidate"]):raise RuntimeError("restored native ridge mismatch")
            if encode(rev)!=(raw,expected):raise RuntimeError("noncanonical archive roundtrip")
            removed=old[:4];active=old[4:]+new
            try:
                candidate,comp=rev.advance(loop,new,retract=removed,expected_sha256=logical,compact=True)
            except ValueError as err:
                if rev.sha256()!=logical:raise RuntimeError("rejected archive revision changed state")
                initial_records=json.loads((d/"initial.json").read_text())["receipts"]
                diagnostic=dict(seed=seed,status="native_exact_original_receipt_refused",reason=str(err),initial_logical_sha256=logical,restored_weight_sha256=data_sha256(restored),
                    canonical_roundtrip=True,restored_weight_matches_independent_native_ridge=True,original_receipts=initial_records,old_receipts=rows1,new_receipts=rows2,
                    matching_original_feature_hashes=sum(x["feature_sha256"]==y["feature_sha256"] for x,y in zip(initial_records,rows1,strict=True)),
                    matching_original_receipt_hashes=sum(x["receipt_sha256"]==y["receipt_sha256"] for x,y in zip(initial_records,rows1,strict=True)),
                    atomic_refusal=True,release_permitted=False)
                (d/"refusal.json").write_text(json.dumps(diagnostic,indent=2,allow_nan=False)+"\n")
                # A loaded old readout is still numerically qualified; independently
                # execute free comparison before any revision.
                reports={}
                for arm,w in ("clean_old",compute_projector_proposal(loop,old)["candidate"]),("archive_restored",restored):
                    core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                    reports[arm]=score_closed_loop(core,cases["old"][1],max_tokens=4)
                core.load_runtime_state(initial,remove_missing_attributes=True)
                if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("final owner rollback mismatch")
                diagnostic["reports"]=reports
                return diagnostic
            ridge=compute_projector_proposal(loop,active)["candidate"]
            if not torch.equal(candidate,ridge):raise RuntimeError("post-restart native ridge mismatch")
            final,final_hash=encode(rev);(d/"revised.lane-subspace").write_bytes(final)
            loaded=decode(loop,final,expected_sha256=final_hash)
            if loaded.sha256()!=rev.sha256() or not torch.equal(loaded.basis.solve().to(candidate),candidate):raise RuntimeError("post-revision reload mismatch")
            reports={}
            for arm,w in ("clean",ridge),("archive_restored",loaded.basis.solve().to(candidate)):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                reports[arm]={k:score_closed_loop(core,cases[k][1],max_tokens=4) for k in ("old","new")}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,initial_logical_sha256=logical,restored_weight_sha256=data_sha256(restored),old_receipts=rows1,new_receipts=rows2,archive_sha256=final_hash,archive_bytes=len(final),revised_logical_sha256=rev.sha256(),compression=comp,stats=rev.basis.report(),reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1447);p.add_argument("--resume",action="store_true");p.add_argument("--expected");a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    if a.resume:
        r=resume(a.assets,a.seed,d,a.expected);(d/"resume.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");return
    first=create(a.assets,a.seed,d);(d/"initial.json").write_text(json.dumps(first,indent=2,allow_nan=False)+"\n")
    subprocess.run([sys.executable,__file__,"--assets",str(a.assets),"--output-dir",str(d),"--seed",str(a.seed),"--resume","--expected",first["archive_sha256"]],check=True)
    last=json.loads((d/"resume.json").read_text())
    if last["initial_logical_sha256"]!=first["logical_sha256"] or last["restored_weight_sha256"]!=first["native_weight_sha256"]:raise RuntimeError("cross-process archive weight mismatch")
    if last.get("status")=="native_exact_original_receipt_refused":
        summary={k:last[k] for k in ("seed","status","reason","canonical_roundtrip","restored_weight_matches_independent_native_ridge","matching_original_feature_hashes","matching_original_receipt_hashes","atomic_refusal")}
        summary.update(initial_bytes=first["archive_bytes"],initial_stats=first["stats"],physical_teacher_ticks=sum(r["actual_ticks"] for r in first["receipts"]+last["old_receipts"]+last["new_receipts"]),metrics={arm:{v:g[v] for v in ("cases","exact","first_correct","physical_ticks")} for arm,g in last["reports"].items()})
        (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary);return
    if first["receipts"]!=last["old_receipts"]:raise RuntimeError("cross-process native capture receipt mismatch")
    summary=dict(seed=a.seed,initial_bytes=first["archive_bytes"],final_bytes=last["archive_bytes"],initial_stats=first["stats"],revised_stats=last["stats"],compression=last["compression"],physical_teacher_ticks=sum(r["actual_ticks"] for r in first["receipts"]+last["old_receipts"]+last["new_receipts"]),exact_native_receipts=len(first["receipts"]),metrics={arm:{k:{v:g[v] for v in ("cases","exact","first_correct","physical_ticks")} for k,g in rr.items()} for arm,rr in last["reports"].items()})
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
