#!/usr/bin/env python3
"""V192 distinct native raster payloads with independent version-bound receipts."""
from __future__ import annotations
import argparse,hashlib,json,sys,tempfile
from pathlib import Path
from contextlib import contextmanager
from functools import wraps
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from ziwago.research.native_continual import SequenceCase
from ziwago.research.on_policy_rehearsal import capture_teacher_positions
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.versioned_raster_dedup import VersionedRasterDedup
@contextmanager
def observe(core,frames):
    c=core.moe_cortex;cls=type(c);orig=cls.step
    @wraps(orig)
    def watch(self,*args,**kw):
        r=orig(self,*args,**kw)
        if self is c:
            for f in r.zone_event_frames:
                z=f.spikes_by_zone
                if not bool(((z==0)|(z==1)).all()):raise RuntimeError("nonbinary native soma")
                e=z.bool().numpy().copy();o=np.zeros(len(e),bool);o[list(f.active_zone_ids)]=True
                if e[~o].any():raise RuntimeError("unobserved event")
                frames.append((f.tick_id,e,o,data_sha256((f.spikes_by_zone,f.mesh_activity,f.mesh_final_source))))
        return r
    cls.step=watch
    try:yield
    finally:cls.step=orig
@torch.no_grad()
def run(path,seed):
    with tempfile.TemporaryDirectory(prefix="lane-raster-dedup-") as directory:
        core=construct(path,seed,Path(directory),False);initial=core.export_runtime_state();anchor=data_sha256(initial);owner=data_sha256(("native-fixture",seed));bank=VersionedRasterDedup(2**20);rows=[];bindings=[];repeated=0;ticks=0
        try:
            cases=tuple(SequenceCase(f"{seed}:{o}:{v}",f"{seed}:{o}:{v}",f"The {o} wears a {v} sticker. Name its color.","old_train",tuple(core.encode_text(v))+(core.eos_token_id,)) for o,v in (("cup","red"),("plate","blue"),("shelf","green"),("brush","white")))
            version_counts=[]
            for ver in range(2):
                if ver:
                    pairs=[TokenizedDialogPair("native-raster-version",core.encode_text(c.prompt),list(c.target_ids[:-1])) for c in cases]
                    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=["spiking","hippocampus"])
                v=data_sha256(core.export_runtime_state());before=bank.report()
                receipt_by_case={}
                for rep in range(3):
                    for case in cases:
                        f=[]
                        with observe(core,f):a,r=capture_teacher_positions(core,case)
                        ticks+=r["cost"]["physical_acquisition_ticks"]
                        if not f:raise RuntimeError("no actual cortical raster")
                        # Capture each actual acquisition as a distinct arrival, grouping only contiguous physical ticks.
                        segments=[];current=[]
                        for row in f:
                            if current and row[0]!=current[-1][0]+1:segments.append(current);current=[]
                            current.append(row)
                        if current:segments.append(current)
                        feature=data_sha256(a.features);ident=data_sha256(case.case_id)
                        sig=[]
                        for k,seg in enumerate(segments):
                            t=seg[0][0];e=np.stack([r[1] for r in seg]);o=np.stack([r[2] for r in seg]);src=data_sha256((owner,v,ident,rep,k,t,tuple(r[3] for r in seg),feature))
                            b=dict(owner=owner,version=v,source=src,identity=ident,tick=t);rid=bank.write(e,o,**b);de,do=bank.read(rid,**b)
                            if not(np.array_equal(de,e) and np.array_equal(do,o)):raise RuntimeError("actual raster receipt mismatch")
                            bindings.append((rid,b,e,o));payload=hashlib.sha256(e.tobytes()+o.tobytes()).hexdigest();sig.append(payload)
                            rows.append(dict(version=v,case=case.case_id,repeat=rep,segment=k,start=t,frames=len(e),spikes=int(e.sum()),receipt=rid,source=src,payload_sha256=payload,feature_sha256=feature))
                        if rep==0:receipt_by_case[case.case_id]=(feature,sig)
                        else:
                            repeated+=int(receipt_by_case[case.case_id]==(feature,sig))
                version_counts.append(dict(version=v,prior=before,after=bank.report()))
            before=bank.report()
            # Verify wrong source/identity cannot select even physically equal content, then
            # retract every third arrival and re-read all remaining exact receipts.
            refusals=0;removed=0
            for i,(rid,b,e,o) in enumerate(bindings):
                if i%3==0:
                    try:bank.read(rid,**{**b,"identity":data_sha256("wrong")})
                    except ValueError:refusals+=1
                    else:raise RuntimeError("wrong identity admitted")
                    bank.retract(rid,**b);removed+=1
                    try:bank.write(e,o,**b)
                    except ValueError:refusals+=1
                    else:raise RuntimeError("retracted source replay admitted")
            for i,(rid,b,e,o) in enumerate(bindings):
                if i%3:
                    de,do=bank.read(rid,**b)
                    if not(np.array_equal(de,e) and np.array_equal(do,o)):raise RuntimeError("retraction changed surviving identity")
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if data_sha256(core.export_runtime_state())!=anchor:raise RuntimeError("owner rollback")
            return dict(seed=seed,actual_acquisition_ticks=ticks,repeat_feature_raster_matches=repeated,versions=version_counts,before=before,after=bank.report(),retractions=removed,refusals=refusals,rows=rows)
        finally:core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);check_assets(a.assets);d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    rr=[run(a.assets,s) for s in (3457,3461)];s=dict(actual_acquisition_ticks=sum(r["actual_acquisition_ticks"] for r in rr),repeat_feature_raster_matches=sum(r["repeat_feature_raster_matches"] for r in rr),before={k:sum(r["before"][k] for r in rr) for k in rr[0]["before"]},after={k:sum(r["after"][k] for r in rr) for k in rr[0]["after"]},retractions=sum(r["retractions"] for r in rr),refusals=sum(r["refusals"] for r in rr),release_permitted=False)
    (d/"raw.json").write_text(json.dumps(rr,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
