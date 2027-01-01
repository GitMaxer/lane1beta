"""Actual one-tick timing including frame construction, sparse HKB read,
matched-angle conversion and native full-organism physical step. Same
disposable owner & RNG restored per arm and repeat. No learning claim."""
import argparse,json,random,time,statistics
from pathlib import Path
import numpy as np
import torch
from .geometry import Geometry,Reader,unit
from .fast import WalshGeometry,LazyReader
from .benchmark import make_core,corpus
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray
from ..blue_distributed_tangent.gram_sham import interact

def run(seed,assets):
    core=make_core(seed,assets);rows,prov=corpus(core,seed,'conditional')
    rng=np.random.default_rng(seed+932);samples=[r for r in rows if r['split']=='held']
    samples=[samples[i]for i in rng.permutation(len(samples))[:48]]
    # Raw anchor is identical across arms; use common actual stock encoder
    # input constructed from the authored three native BPE IDs.
    ids=prov['token_ids'];raws=[]
    try:
        core.configure_online_learning(enabled=False)
        for r in samples:
            a,b,c=r['key']
            raws.append(unit(core.compute_stimulus_vec64([ids[a],ids[12+b],ids[18+c]]).detach().cpu().numpy().reshape(64).astype(float)))
        initial=core.export_runtime_state();pin=data_sha256(initial);tr=torch.random.get_rng_state().clone();py=random.getstate();nr=np.random.get_state()
        def restore():
            core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);random.setstate(py);np.random.set_state(nr)
            req(data_sha256(core.export_runtime_state())==pin,'identical physical owner')
        basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
        models={}
        for name,mode,G in [('embedded','embedded',Geometry),('external','external',Geometry),('factor_qr','factorized',Geometry),('factor_walsh','factorized',WalshGeometry)]:
            g=G(seed+12150);fit=[r for r in rows if r['split']=='fit'];cal=[r for r in rows if r['split']=='cal']
            m=LazyReader.fit(g,mode,512,[g.frame(r['roles'],mode)for r in fit],np.array([r['y']for r in fit]),[g.frame(r['roles'],mode)for r in cal],np.array([r['y']for r in cal]))
            models[name]=(g,mode,m)
        arms=['stock','embedded','external','factor_qr','factor_walsh'];results={a:[] for a in arms}
        for rep in range(3):
            order=list(rng.permutation(arms))
            for arm in order:
                restore();rec=[]
                for j,(r,raw) in enumerate(zip(samples,raws)):
                    before=int(core.chemistry.tick);c0=int(core.moe_cortex.global_clock_tick)
                    start=time.perf_counter_ns()
                    if arm=='stock':y=raw
                    else:
                        g,mode,rd=models[arm]
                        frame=g.frame(r['roles'],mode)
                        atp=float(core.chemistry.zone_atp.mean());ado=float(core.chemistry.zone_ado.mean())
                        full,idx,weights=rd.read(frame,3,atp,ado)
                        z=full.ravel()@basis;y=interact(raw,unit(z),.22)
                    mid=time.perf_counter_ns()
                    out=core._single_tick_cortical_step(torch.as_tensor(y,dtype=torch.float32),hippocampal_learning_override=False)
                    end=time.perf_counter_ns()
                    req(int(core.chemistry.tick)==before+1 and int(core.moe_cortex.global_clock_tick)==c0+1,'actual one physical tick')
                    rec.append(dict(key=r['key'],read_ns=mid-start,physical_ns=end-mid,total_ns=end-start,raw=hasharray(raw),presented=hasharray(y),spikes=float(out.zone_spikes.sum()),atp=float(core.chemistry.zone_atp.mean()),ado=float(core.chemistry.zone_ado.mean()),tick=before+1))
                results[arm].append(rec)
        restore()
        return dict(seed=seed,initial=pin,restored=True,scope='actual_one_tick_full_organism_untrained_matched_anchor',results=results,source=prov)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[12079,12083]);a=p.parse_args()
    res=[]
    for seed in a.seeds:
        res.append(run(seed,a.assets));a.out.write_text(json.dumps(res,allow_nan=False));print(seed,flush=True)
