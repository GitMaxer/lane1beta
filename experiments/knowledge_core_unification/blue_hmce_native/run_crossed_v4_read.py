#!/usr/bin/env python3
"""Read-only actual full-vocab V4 A crossed-factor native panel.

All rows use response=None (no teacher inventory or training). Geometry fit/cal
source evidence only. Independent V3 read-basis audit happens after receipt.
"""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as eng
import native_adapter as pre
import post_cleanup_adapter as post
import crossed_v4_adapter as v
import crossed_panel as v4

def run(a,emit):
    eng.req(hashlib.sha256(Path(v4.__file__).read_bytes()).hexdigest()=="32a924a4b89b642a9afd9df1fbfb883c1d22d0143467d945a7a82e1946423e9f","exact crossed source design pin")
    eng.req(all(eng.sha(Path(m.__file__).read_bytes())==pin for m,pin in eng.PINS.items()),"exact native observer pins")
    torch,Flat,Pair,GenerationCase,score_raw,nr,observe=eng.ar.source(a.repo,a.assets)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    start=time.monotonic();eng.req(eng.ar.available()>=3145728,"resource start")
    def guard():eng.req(time.monotonic()-start<a.seconds and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and eng.ar.available()>=1572864,"bounded read-only native owner")
    core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    try:
        ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
        ss,cert=v.compact("A")
        rows=[dict(key=s.source_id,prompt=s.prompt,prompt_ids=tuple(core.encode_text(s.prompt)),response=None,response_ids=(),split=s.split,phase=s.phase,template=s.template,raw_sha=s.digest)for s in ss]
        eng.req(len(rows)==120 and len({x["prompt_ids"]for x in rows})==120,"exact distinct BPE source inventory")
        owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector)
        snapshot=core.export_runtime_state();tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snapshot,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr)
            eng.req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==0,"exact pristine read owner")
        # Explicit source-only dependency injection in this fresh process.
        for mod in (pre,post):
            mod.Source=v.Source;mod.parse=v.parse;mod.bpe_witness=v.bpe_witness
        pre.observations=v.observations;pre.direction=v.direction
        eng.na=post
        emit(dict(stage="start",seed=a.seed,runtime=eng.ar.RUNTIME,owner=owner,W=W,vocabulary=50257,native_dim=64,numpy=np.__version__,torch=torch.__version__,mode_list=a.modes,orders=["A"],mechanical=True,scope="V4 prospective read-only source geometry; no teacher inventory/updates",source_certificate=cert,sources=[dict(source=s.source_id,raw_sha=s.digest,raw=s.prompt,split=s.split,phase=s.phase,template=s.template,revision=s.revision,group=s.group,bits=s.bits)for s in ss],cases=rows))
        x=rows[:2]
        bare=eng.panel(core,x,ids,nr,observe,GenerationCase,score_raw,"stock-bare","stock",None,ss,emit,guard,scope_enabled=False)
        wr=eng.panel(core,x,ids,nr,observe,GenerationCase,score_raw,"stock-wrapped","stock",None,ss,emit,guard)
        eng.req(all(all(bare[k][f]==wr[k][f]for f in("actual","ranks","receipts","events","owner_after","W_after"))for k in bare),"actual stock parent wrapper parity")
        emit(dict(stage="stock_off_parity",status="PASS",cases=2));restore()
        atlas,rec=v.make_atlas("A",seed=a.seed,rows=ss);emit(dict(stage="atlas_fit",order="A",first_phase="A",**rec))
        outcomes=[]
        for m in a.modes:
            guard();restore();emit(dict(stage="arm_start",mode=m,order="A",owner=nr.digest(core),clock=int(core.chemistry.tick)))
            result=eng.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,"pre-first",m,atlas,ss,lambda r:emit(dict(r,arm=m,order="A")),guard)
            summary={}
            for split in("fit","cal","heldout"):
                z=[r for r in result.values()if r["split"]==split]
                summary[split]=dict(n=len(z),actual_eventful_first=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in z),physical_ticks=sum(r["actual"]["physical_ticks"]for r in z))
            o=dict(stage="arm_terminal",mode=m,order="A",status="COMPLETE",summary=summary,training_lessons=0,training_ticks=0,release_permitted=False)
            outcomes.append(o);emit(o);restore();emit(dict(stage="arm_restored",mode=m,order="A",owner=nr.digest(core),clock=0,W=W))
        emit(dict(stage="terminal",status="READ_ONLY_COMPLETE",outcomes=outcomes,owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
    finally:core.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=[3461,3467],default=3461);p.add_argument("--modes",nargs="+",choices=post.MODES,default=["stock","adaptive","sham"]);p.add_argument("--seconds",type=int,default=3000);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
    eng.req(not a.out.exists()and len(set(a.modes))==len(a.modes),"unique output and arms")
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n";written+=len(l);eng.req(written<=700*1024**2,"evidence size");f.write(l);f.flush()
        try:run(a,emit)
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=="__main__":main()
