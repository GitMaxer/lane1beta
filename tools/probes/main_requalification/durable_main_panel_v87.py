#!/usr/bin/env python3
"""V87 detached exact-main independent native merge/receipt/archive probe."""
from __future__ import annotations
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research.public_bpe_helpers import check_assets,construct,verify_codec
from tools.probes.deep_research.subspace_main_panel_v68 import inventory,capture_actual
from tools.probes.deep_research.native_continual import compute_projector_proposal,score_closed_loop
from tools.probes.deep_research.subspace_revision import SubspaceRevision,receipt
from tools.probes.deep_research.subspace_merge import merge
from tools.probes.deep_research.subspace_archive import encode,decode
from tools.probes.deep_research.training_capture_envelope import encode as ce,decode as cd
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(path,seed,arm):
    with tempfile.TemporaryDirectory(prefix="lane-main-durable-") as work:
        core=construct(path,seed,Path(work),False)
        try:
            loop=core.spiking_language_loop;train,test=inventory(core,seed);codec=verify_codec(core,path,{"old":(train,test)})
            initial=core.export_runtime_state();anchor=data_sha256(initial);caps=[];rows=[]
            for c in train:
                cap,ticks=capture_actual(core,c);caps.append(cap);rows.append(dict(case=c.case_id,feature_sha256=data_sha256(cap.features),receipt_sha256=receipt(cap),actual_ticks=ticks))
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("native acquisition rollback mismatch")
            ref=compute_projector_proposal(loop,caps[2:])["candidate"]
            stats={}
            if arm=="durable":
                a=SubspaceRevision(loop);a.advance(loop,caps[:2],expected_sha256=a.sha256());b=SubspaceRevision(loop);b.advance(loop,caps[2:],expected_sha256=b.sha256())
                x,xh=encode(a);y,yh=encode(b);a=decode(loop,x,expected_sha256=xh);b=decode(loop,y,expected_sha256=yh)
                rev,info=merge(loop,a,b,left_sha256=a.sha256(),right_sha256=b.sha256());initial_fit=compute_projector_proposal(loop,caps)["candidate"]
                full=rev.basis.solve().to(ref);old=[];bytes_=0
                for c in caps[:2]:
                    raw,h=ce(c);bytes_+=len(raw);old.append(cd(loop,raw,expected_sha256=h,expected_receipt_sha256=rev.active[c.case_id]))
                candidate,comp=rev.advance(loop,[],retract=old,expected_sha256=rev.sha256(),compact=True)
                final,fh=encode(rev);loaded=decode(loop,final,expected_sha256=fh)
                restored=loaded.basis.solve().to(ref)
                if not torch.equal(candidate,restored):raise RuntimeError("archive reload mismatch")
                stats=dict(merge=info,compression=comp,stats=rev.basis.report(),shard_archive_bytes=[len(x),len(y)],envelope_bytes=bytes_,final_archive_bytes=len(final),initial_weight_bit_exact=torch.equal(full,initial_fit),initial_weight_max_abs=float((full-initial_fit).abs().max()),revised_weight_bit_exact=torch.equal(ref,restored),revised_weight_max_abs=float((ref-restored).abs().max()))
                weight=restored
            else:weight=ref
            loop.w_projector.copy_(weight);report=score_closed_loop(core,test,max_tokens=4)
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("final owner rollback mismatch")
            return dict(arm=arm,seed=seed,receipts=rows,codec_exact=len(codec),stats=stats,w_sha256=data_sha256(weight),report=report,release_permitted=False)
        finally:core.close()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--assets",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True);runs=[run(a.assets,1553,k) for k in ("clean","durable")]
    (d/"raw.json").write_text(json.dumps(runs,indent=2,allow_nan=False)+"\n")
    x,y=runs;summary=dict(teacher_ticks=sum(r["actual_ticks"] for a in runs for r in a["receipts"]),teacher_pairs_equal=sum(a["feature_sha256"]==b["feature_sha256"] for a,b in zip(x["receipts"],y["receipts"],strict=True)),weight_hash_equal=x["w_sha256"]==y["w_sha256"],free_rows_equal=sum(a==b for a,b in zip(x["report"]["rows"],y["report"]["rows"],strict=True)),stats=y["stats"],metrics={r["arm"]:{k:r["report"][k] for k in ("cases","exact","first_correct","physical_ticks")} for r in runs})
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print(summary)
if __name__=="__main__":main()
