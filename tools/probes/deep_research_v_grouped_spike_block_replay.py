#!/usr/bin/env python3
"""V186 fresh native downstream grouped projection replay under same exact event archive."""
from __future__ import annotations
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research_v_nmnist_transfer import manifest
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions
from ziwago.research.nmnist_events import DIM,event_bins
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.spike_block_archive import encode,SpikeBlockArchive
from tools.probes.binary_event_codec import encode as legacy_encode,decode as legacy_decode
@torch.no_grad()
def layer(x,w,seed,scale):
    nout,nin=w.shape;pool=USNeuronPool(nout,USNeuronCfg(stochastic=False));pool.reset_state(1);zero=torch.zeros(1,nout)
    syn=GenesisSynapse(nin,nout,USSynapseCfg(density=.1),seed=seed);syn.mask.copy_(w>0);syn._invalidate_mask_cache();syn.w_slow.copy_(scale*w);syn.w_fast.zero_();syn.externally_clocked=True;syn.learning_enabled=False;syn.glutamine_rate=16.
    rows=[];receipts=[]
    for v in x:
        ampa=syn.drive(v[None]);out=pool.step(ampa,zero,zero,capture_refractory_dwell=True)
        s=out.s[0];r=out.refractory_dwell_summary
        if not r["valid"] or r["emitted_supra_count"]!=int(s.sum()) or not bool(((s==0)|(s==1)).all()):raise RuntimeError("native binary comparator")
        syn.advance_time(1.,s_pre=v,s_post=out.s,decay_weights=False,plasticity_enabled=False,spend_resource=True)
        rows.append(s.clone());receipts.append(data_sha256((ampa,s,syn.u_syn,pool.v_s,pool.theta)))
    return torch.stack(rows),receipts
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--prior-dir",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args()
    torch.set_num_threads(1);m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);rows=[];inv=[];rng=np.random.default_rng(3361);g=torch.Generator().manual_seed(3361)
    eye=torch.eye(DIM);w=torch.cat((eye,(eye+eye[torch.randperm(DIM,generator=g)])*.5));w2=torch.zeros(16,64)
    for i in range(16):w2[i,torch.randperm(64,generator=g)[:16]]=1.
    with zipfile.ZipFile(a.assets/"Test.zip") as f:
        names=sorted(n for n in f.namelist() if n.endswith(".bin") and n not in ex)
        for n in rng.permutation(names):
            n=str(n);raw=f.read(n);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h in hashes or rc["cropped"]:continue
            hashes.add(h);event,receipt=layer(x,w,3361,2.)
            e=event.bool().numpy()[:,None,None,:];o=np.ones(e.shape[:2],dtype=bool)
            anchor=bytes.fromhex(data_sha256((h,receipt,event)))
            start=time.perf_counter_ns();legacy=legacy_encode(e,o,start_tick=0,source_anchor=anchor);mid=time.perf_counter_ns();lep,lo,_=legacy_decode(legacy,source_anchor=anchor,start_tick=0);last=time.perf_counter_ns()
            if not np.array_equal(lep,e) or not np.array_equal(lo,o):raise RuntimeError("legacy archive mismatch")
            baseline,base_receipt=layer(event,w2,3371,2.);inv.append(dict(index=n,split="Test",sha256=h,events=rc["events"],role="test"))
            for chunk in (8,16,32,72):
                t0=time.perf_counter_ns();blob=encode(e,o,source_anchor=anchor,start_tick=0,chunk=chunk);t1=time.perf_counter_ns();ix=SpikeBlockArchive(blob,source_anchor=anchor,packet_sha256=hashlib.sha256(blob).hexdigest());de,do,full=ix.read();t2=time.perf_counter_ns()
                se,so,partial=ix.read(20,40)
                if not(np.array_equal(de,e) and np.array_equal(do,o) and np.array_equal(se,e[20:40]) and np.array_equal(so,o[20:40])):raise RuntimeError("block archive mismatch")
                replay,rec=layer(torch.from_numpy(de[:,0,0,:]).float(),w2,3371,2.)
                if not torch.equal(replay,baseline) or rec!=base_receipt:raise RuntimeError("actual downstream physical replay mismatch")
                rows.append(dict(index=n,chunk=chunk,source_sha256=anchor.hex(),raster_sha256=data_sha256(event),legacy_bytes=len(legacy),block_bytes=len(blob),dense_float_bytes=event.numel()*4,dense_bool_bytes=e.nbytes,full_payload_bytes=full,partial_payload_bytes=partial,legacy_encode_ns=mid-start,legacy_decode_ns=last-mid,block_encode_ns=t1-t0,block_auth_decode_ns=t2-t1,input_spikes=int(event.sum()),downstream_spikes=int(replay.sum()),downstream_replay_ticks=len(rec),exact=True))
            if len(inv)==24:break
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=prior,inventory=inv,release_permitted=False),indent=2)+"\n")
    (d/"rows.json").write_text(json.dumps(rows,indent=2)+"\n")
    metrics={}
    for c in (8,16,32,72):
        r=[v for v in rows if v["chunk"]==c];metrics[c]={k:sum(v[k] for v in r) for k in ("legacy_bytes","block_bytes","dense_float_bytes","dense_bool_bytes","full_payload_bytes","partial_payload_bytes","input_spikes","downstream_spikes","downstream_replay_ticks")};metrics[c].update({k:float(np.median([v[k] for v in r])) for k in ("legacy_encode_ns","legacy_decode_ns","block_encode_ns","block_auth_decode_ns")})
    s=dict(metrics=metrics,recordings=len(inv),source_ticks=len(inv)*72,baseline_downstream_ticks=len(inv)*72,actual_replay_ticks=sum(v["downstream_replay_ticks"] for v in rows),release_permitted=False)
    (d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
