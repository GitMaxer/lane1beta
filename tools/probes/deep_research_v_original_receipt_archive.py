#!/usr/bin/env python3
"""V82 actual native original receipt envelope cross-process revision."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile,subprocess
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct,verify_codec
from tools.probes.deep_research_v_public_subspace_projector import inventory
from tools.probes.deep_research_v_subspace_archive import acquire
from ziwago.research.native_continual import compute_projector_proposal,score_closed_loop
from ziwago.research.subspace_revision import SubspaceRevision,receipt
from ziwago.research.subspace_archive import encode as archive_encode,decode as archive_decode
from ziwago.research.training_capture_envelope import encode,decode
from ziwago.organism.trainer_handoff import data_sha256

def digest(raw):return hashlib.sha256(raw).hexdigest()
@torch.no_grad()
def create(path,seed,folder):
    with tempfile.TemporaryDirectory(prefix="lane-v82-create-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);codec=verify_codec(core,path,cases)
            base=data_sha256(core.export_runtime_state());caps,rows=acquire(core,cases["old"][0])
            rev=SubspaceRevision(loop);w,_=rev.advance(loop,caps,expected_sha256=rev.sha256())
            if not torch.equal(w,compute_projector_proposal(loop,caps)["candidate"]):raise RuntimeError("initial native ridge parity failed")
            a,ah=archive_encode(rev);(folder/"archive.bin").write_bytes(a);records=[]
            for i,cap in enumerate(caps):
                raw,h=encode(cap);(folder/f"capture-{i}.bin").write_bytes(raw)
                records.append(dict(index=i,case=cap.case_id,sha256=h,receipt_sha256=receipt(cap),bytes=len(raw)))
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("initial owner changed")
            return dict(seed=seed,archive_sha256=ah,archive_bytes=len(a),revision_sha256=rev.sha256(),native_weight_sha256=data_sha256(w),receipts=records,actual_receipts=rows,codec=codec)
        finally:core.close()
@torch.no_grad()
def resume(path,seed,folder,claimed_manifest_sha):
    raw=(folder/"manifest.json").read_bytes()
    if digest(raw)!=claimed_manifest_sha:raise ValueError("unattested manifest")
    m=json.loads(raw)
    with tempfile.TemporaryDirectory(prefix="lane-v82-resume-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;cases,_=inventory(core,seed);initial=core.export_runtime_state();base=data_sha256(initial)
            rev=archive_decode(loop,(folder/"archive.bin").read_bytes(),expected_sha256=m["archive_sha256"]);before=rev.sha256()
            if before!=m["revision_sha256"]:raise RuntimeError("archive logical mismatch")
            old=tuple(decode(loop,(folder/f"capture-{r['index']}.bin").read_bytes(),expected_sha256=r["sha256"],expected_receipt_sha256=rev.active[r["case"]]) for r in m["receipts"])
            if not all(receipt(c)==r["receipt_sha256"] for c,r in zip(old,m["receipts"],strict=True)):raise RuntimeError("original receipt mismatch")
            reacq,rows1=acquire(core,cases["old"][0]);new,rows2=acquire(core,cases["new"][0])
            if not torch.equal(rev.basis.solve().to(loop.w_projector),compute_projector_proposal(loop,reacq)["candidate"]):raise RuntimeError("independent old ridge mismatch")
            controls={}
            try:rev.advance(loop,[],retract=reacq[:1],expected_sha256=before,compact=True)
            except ValueError:controls["reacquired_rejected"]=rev.sha256()==before
            else:raise RuntimeError("reacquired receipt admitted")
            a=(folder/"capture-0.bin").read_bytes();b=a[:-1]+bytes([a[-1]^1])
            try:decode(loop,b,expected_sha256=digest(b),expected_receipt_sha256=rev.active[old[0].case_id])
            except ValueError:controls["rehash_tamper_rejected"]=True
            else:raise RuntimeError("tamper admitted")
            retro,comp=rev.advance(loop,new,retract=old[:4],expected_sha256=before,compact=True)
            ref=compute_projector_proposal(loop,old[4:]+new)["candidate"]
            independent=compute_projector_proposal(loop,reacq[4:]+new)["candidate"]
            parity=dict(clean_bit_exact=torch.equal(retro,ref),independent_bit_exact=torch.equal(retro,independent),clean_max_abs=float((retro-ref).abs().max()),independent_max_abs=float((retro-independent).abs().max()),clean_reference_max_abs=float(ref.abs().max()))
            if not torch.isfinite(retro).all():raise RuntimeError("nonfinite revised weight")
            after=rev.sha256()
            try:rev.advance(loop,[],retract=old[:1],expected_sha256=after,compact=True)
            except ValueError:controls["second_retraction_rejected"]=rev.sha256()==after
            else:raise RuntimeError("second retraction admitted")
            final,fh=archive_encode(rev);loaded=archive_decode(loop,final,expected_sha256=fh)
            if not torch.equal(loaded.basis.solve().to(ref),retro):raise RuntimeError("revised archive roundtrip mismatch")
            reports={}
            for arm,w in ("clean",ref),("restart_revised",loaded.basis.solve().to(ref)):
                core.load_runtime_state(initial,remove_missing_attributes=True);loop=core.spiking_language_loop;loop.w_projector.copy_(w)
                reports[arm]={k:score_closed_loop(core,cases[k][1],max_tokens=4) for k in ("old","new")}
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=base:raise RuntimeError("final owner rollback mismatch")
            return dict(seed=seed,original_receipts_matching=len(old),reacquired_feature_matches=sum(data_sha256(a.features)==data_sha256(b.features) for a,b in zip(old,reacq)),reacquired_receipt_matches=sum(receipt(a)==receipt(b) for a,b in zip(old,reacq)),
                controls=controls,weight_parity=parity,revised_archive_bytes=len(final),revised_archive_sha256=fh,rank_compaction=comp,stats=rev.basis.report(),actual_old=rows1,actual_new=rows2,reports=reports,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--seed",type=int,default=1447);p.add_argument("--resume-folder",type=Path);p.add_argument("--manifest-sha");a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    if a.resume_folder:
        r=resume(a.assets,a.seed,a.resume_folder,a.manifest_sha);(d/"resume.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");return
    with tempfile.TemporaryDirectory(prefix="lane-v82-artifacts-") as folder:
        folder=Path(folder);m=create(a.assets,a.seed,folder);raw=json.dumps(m,sort_keys=True,allow_nan=False).encode();(folder/"manifest.json").write_bytes(raw)
        (d/"initial.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
        subprocess.run([sys.executable,__file__,"--assets",str(a.assets),"--output-dir",str(d),"--seed",str(a.seed),"--resume-folder",str(folder),"--manifest-sha",digest(raw)],check=True)
    r=json.loads((d/"resume.json").read_text());s={k:r[k] for k in ("seed","original_receipts_matching","reacquired_feature_matches","reacquired_receipt_matches","controls","weight_parity","revised_archive_bytes","rank_compaction","stats")}
    s.update(initial_archive_bytes=m["archive_bytes"],original_envelope_bytes=sum(x["bytes"] for x in m["receipts"]),teacher_ticks=sum(x["actual_ticks"] for x in m["actual_receipts"]+r["actual_old"]+r["actual_new"]),raw_free_parity=sum(x==y for k in ("old","new") for x,y in zip(r["reports"]["clean"][k]["rows"],r["reports"]["restart_revised"][k]["rows"],strict=True)),
        metrics={arm:{k:{v:g[v] for v in ("cases","exact","first_correct","physical_ticks")} for k,g in rr.items()} for arm,rr in r["reports"].items()})
    (d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s)
if __name__=="__main__":main()
