#!/usr/bin/env python3
"""Actual native clocks and portable shared-clock authenticated receipt continuation."""
from __future__ import annotations
import argparse,hashlib,json,sys,zipfile,math,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis
from tools.probes import deep_research_v_shd_sparse_eligibility_receipt as aud
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.affine_eligibility_window import coefficients
from ziwago.research.sparse_eligibility_receipt import SparseEligibilityReceipt
from ziwago.research.chunked_eligibility_receipt import ChunkedEligibilityReceipt
from ziwago.research.eligibility_receipt_archive import pack,restore
from ziwago.organism.trainer_handoff import data_sha256
@torch.no_grad()
def run(x,seed):
    width=x.shape[1];s=GenesisSynapse(width,64,USSynapseCfg(density=.65),seed=seed);s.externally_clocked=True;s.learning_enabled=False
    sparse=SparseEligibilityReceipt(width);chunk={k:ChunkedEligibilityReceipt(width) for k in (24,)}
    aa=[];bb=[];rr=[];exact=torch.zeros(width,dtype=torch.float64);initial=torch.linspace(-.5,.5,width,dtype=torch.float64);initial_exact=initial.clone()
    archives=[];binding=data_sha256((s.mask,seed,x));time_exact=time_sparse=0;times={k:0 for k in chunk};errs={k:0. for k in chunk}
    for t,v in enumerate(x):
        dt=(.1,1.,2.,.5)[t%4];gln=(4.,16.,1.,8.)[t%4];s.glutamine_rate=gln
        base=v.clamp(0,.35);early=t<len(x)//2;pre=base
        before=s.u_syn.clone();s.advance_time(dt,s_pre=pre,decay_weights=False,plasticity_enabled=False)
        dpre=base if early else torch.zeros_like(base);a,b=coefficients(before,s.u_syn,pre,dpre,dt,gln,s.mask);rho=math.exp(-dt*gln/500.)
        start=time.perf_counter_ns();exact=a*exact+b;time_exact+=time.perf_counter_ns()-start;initial_exact=a*initial_exact+b
        start=time.perf_counter_ns();sparse.add(a,b,rho);time_sparse+=time.perf_counter_ns()-start
        aa.append(a);bb.append(b);rr.append(rho)
        if len(aa)>24:aa.pop(0);bb.pop(0);rr.pop(0)
        for k,r in chunk.items():
            n=(t+1)%k
            if n==0 or t==len(x)-1:
                take=k if n==0 else n
                start=time.perf_counter_ns();r.add(torch.stack(aa[-take:]),torch.stack(bb[-take:]),torch.tensor(rr[-take:],dtype=torch.float64));times[k]+=time.perf_counter_ns()-start
                errs[k]=max(errs[k],float((r.endpoint()-exact).abs().max()),float((r.endpoint(initial)-initial_exact).abs().max()))
                start=time.perf_counter_ns();blob=pack(r,binding);mid=time.perf_counter_ns();sha=hashlib.sha256(blob).hexdigest();z=restore(blob,binding,sha);end=time.perf_counter_ns()
                if not torch.equal(z.endpoint(initial),r.endpoint(initial)):raise RuntimeError("archive endpoint drift")
                try:restore(blob,"00"*32,sha)
                except ValueError:pass
                else:raise RuntimeError("stale owner archive accepted")
                z.peak_chunk_bytes=r.peak_chunk_bytes;chunk[k]=z;archives.append(dict(bytes=len(blob),pack_ns=mid-start,restore_ns=end-mid,sha256=sha))
    records=[]
    for k,r in chunk.items():
        z=r.report()
        if errs[k]>2e-13 or z["surviving_events"]!=sparse.report()["surviving_events"]:raise RuntimeError("actual chunk receipt mismatch")
        records.append(dict(chunk=k,error=errs[k],chunk_ns=times[k],exact_ns=time_exact,sparse_ns=time_sparse,archive_restores=len(archives),archive_bytes=sum(v["bytes"] for v in archives),final_archive_bytes=archives[-1]["bytes"],pack_ns=sum(v["pack_ns"] for v in archives),restore_ns=sum(v["restore_ns"] for v in archives),**z))
    return records
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--matched-inventory",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args()
    torch.set_num_threads(1);prior=json.loads(a.matched_inventory.read_text());m=(aud if a.acoustic else vis).manifest(a.assets)
    if m!=prior["asset_hashes"]:raise RuntimeError("matched manifest drift")
    if a.acoustic:
        import h5py
        file=h5py.File(a.assets/"shd_train.h5","r")
    else:file=zipfile.ZipFile(a.assets/"Train.zip")
    rows=[];ticks=0
    with file as f:
        for u in prior["runs"]:
            for rec in u["inventory"]:
                idx=rec["index"]
                if a.acoustic:
                    x,total,cropped=aud.event_bins(f["spikes/times"][idx],f["spikes/units"][idx])
                    if cropped:raise RuntimeError("cropped source")
                else:
                    raw=f.read(idx);x,rc=vis.event_bins(raw)
                    if hashlib.sha256(raw).hexdigest()!=rec["sha256"] or rc["cropped"]:raise RuntimeError("raw drift")
                if data_sha256(x)!=rec["input_sha256"]:raise RuntimeError("source drift")
                rows.extend(dict(seed=u["seed"],index=idx,**v) for v in run(x,u["seed"]));ticks+=len(x)
            print(u["seed"],flush=True)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"inventory.json").write_text(json.dumps(dict(**prior,matched_source=str(a.matched_inventory),repeat_source_intentional=True),indent=2)+"\n")
    (d/"rows.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    groups={}
    for k in (24,):
        v=[r for r in rows if r["chunk"]==k];groups[k]={j:sum(r[j] for r in v) for j in v[0] if j not in ("chunk","seed","index","error")};groups[k]["max_error"]=max(r["error"] for r in v)
    s=dict(groups=groups,actual_native_clock_calls=ticks,release_permitted=False);(d/"summary.json").write_text(json.dumps(s,indent=2)+"\n");print(s)
if __name__=="__main__":main()
