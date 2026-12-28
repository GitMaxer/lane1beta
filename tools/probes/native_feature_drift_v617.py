#!/usr/bin/env python3
"""Verify actual source-feature archives and compare matched pre/post rows."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_feature_drift_transport import drift_transport_audit

def load(d,path,label):
    a=d[label+"_feature_archive"];rows=d[label+"_capture_receipts"]
    x,y=load_teacher_features(path.parent/a["file"],a,rows,expected_anchor_sha256=a["source_anchor_W_sha256"],expected_archive_sha256=a["sha256"])
    index={};i=0
    for r in rows:
        for p in r["positions"]:
            if p["eventful"]:
                assert y[i]==p["target"]
                key=(r["key"],p["position"],p["target"])
                if key in index:raise RuntimeError("duplicate actual capture")
                index[key]=x[i];i+=1
    assert i==len(x)
    return index
def main():
    p=argparse.ArgumentParser();p.add_argument("--panel",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    d=json.loads(a.panel.read_text());pre=load(d,a.panel,"A_pre");post=load(d,a.panel,"A_post");keys=sorted(pre.keys()&post.keys())
    r=drift_transport_audit(torch.stack([pre[k] for k in keys]),torch.stack([post[k] for k in keys]),[k[0] for k in keys])
    r.update(panel=a.panel.name,pre_eventful=len(pre),post_eventful=len(post),lost_eventful=len(pre.keys()-post.keys()),
             gained_eventful=len(post.keys()-pre.keys()),pre_capture_is_pre_acquired_W=True,
             note="A_pre capture was before acquired W fit; post is after native B learning. This mixes observed read/physiology changes and is not clean causal W attribution.")
    a.out.write_text(json.dumps(r,indent=2)+"\n");print(r["baseline"],r["ridge_transport"],flush=True)
if __name__=="__main__":main()
