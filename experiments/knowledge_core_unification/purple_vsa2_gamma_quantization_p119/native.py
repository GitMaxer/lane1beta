"""Fixed-budget actual BPE gamma-role quantization experiment."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_compositional_source_p113.native import capture
from ..global_merge.native_memory_response import unit
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer

SEEDS=(10351,10353,10357)
CAL_PAIRS=(("Alice","Bob"),("Carol","David"),("Erin","Frank"),("Grace","Henry"),("Irene","Jack"),("Kate","Leo"))
HELD_PAIRS=(("Maximilian","Annalise"),("Isabella","Theodore"),("Zhi Wei","Genevieve"),
            ("Alessandro","Samantha"),("Frederick","Cassandra"),("Benjamin","Seraphina"),
            ("Mara","Ellis"),("Niko","Jules"))
CAL_VERBS=("helped","greeted","noticed","admired")
HELD_VERBS=("reassured","examined","welcomed","applauded","remembered","understood")
MODES=("clean","jitter","drop")

def trial(core,seed,torch):
    def collect(pairs,verbs):
        rows=[];pins=[]
        for a,b in pairs:
            for verb in verbs:
                for reverse in (False,True):
                    text,v,sp,h=capture(core,b if reverse else a,a if reverse else b,verb,".")
                    first,second=[unit(v[x:y].mean(0,dtype=float)) for x,y in sp]
                    mid=unit(v[sp[0][1]:sp[1][0]].mean(0,dtype=float))
                    rows.append([first,mid,second]);pins.append(h)
        assert len(set(pins))==len(pins)
        return np.asarray(rows),pins
    cal,cp=collect(CAL_PAIRS,CAL_VERBS);held,hp=collect(HELD_PAIRS,HELD_VERBS)
    assert not set(cp)&set(hp)
    maxrole=np.clip(1.10*np.max(np.abs(cal),axis=(0,2)),.12,.5)
    maxglobal=float(np.max(maxrole))
    scales={"native_fixed":np.array([.5]*3),"global_cal":np.array([maxglobal]*3),"role_cal":maxrole}
    rng=np.random.default_rng(seed+80000)
    # exact matched cell corruption; clean event bin is scale-specific
    # but jitter offsets/drop masks are one fixed table shared by arms.
    jitter=rng.integers(-1,2,size=held.shape)
    keep=rng.random(held.shape)>=.10
    results={}
    for label,sc in scales.items():
        modes={}
        for mode in MODES:
            recovered=np.zeros_like(held);clipped=0;events=0
            codecs=[ThetaGammaSpikingPhaseMultiplexer(d_vec=64,n_gamma_slots=1,bins_per_gamma=20,value_scale=float(x)) for x in sc]
            for i,row in enumerate(held):
                for j,v in enumerate(row):
                    codec=codecs[j];name=codec.ROLE_SLOT_NAMES[0]
                    raster,_=codec.encode_roles_into_theta_spike_train({name:torch.as_tensor(v)})
                    clipped+=codec.last_encode_report["clipped_components"][name]
                    assert int(raster.count_nonzero())==64
                    if mode=="jitter":
                        t,n=raster.nonzero(as_tuple=True);order=torch.as_tensor(jitter[i,j,n.numpy()])
                        raster.zero_();raster[(t+order).clamp(0,19),n]=1
                    elif mode=="drop":
                        raster[:,~torch.as_tensor(keep[i,j])]=0
                    events+=int(raster.count_nonzero())
                    d,report=codec.decode_roles_from_theta_spike_train(raster,return_report=True)
                    recovered[i,j]=d[name].numpy()
            # Stable unique anchors per role from original real numeric
            # views. Diagnostic nearest-angle reconstruction oracle.
            wrong=correct=ties=collisions=0
            for j in range(3):
                basis,idx=np.unique(held[:,j],axis=0,return_inverse=True)
                dec=np.array([unit(v) for v in recovered[:,j]])
                sims=dec@basis.T
                for i,s in enumerate(sims):
                    if len(s)>1 and np.sort(s)[-1]-np.sort(s)[-2]<=1e-12:ties+=1
                    elif int(np.argmax(s))==idx[i]:correct+=1
                    else:wrong+=1
                if mode=="clean":
                    da=np.unique(np.stack([recovered[np.flatnonzero(idx==k)[0],j] for k in range(len(basis))]),axis=0)
                    collisions+=len(basis)-len(da)
            diff=(recovered-held)**2;normed=np.array([[unit(v) for v in row] for row in recovered])
            modes[mode]=dict(mse=float(diff.mean()),max_row_mse=float(diff.mean(-1).max()),
                mean_cos=float(np.mean(np.sum(normed*held,axis=-1))),
                clipped=clipped,events=events,correct_anchor=correct,wrong_anchor=wrong,ties=ties,
                collisions_clean=collisions if mode=="clean" else None,
                recovered_sha=sha256(recovered.astype("<f4").tobytes()).hexdigest())
        results[label]=modes
    r=results["role_cal"];base=results["native_fixed"];other=results["global_cal"]
    gate=(r["clean"]["mse"]<min(base["clean"]["mse"],other["clean"]["mse"])
          and r["clean"]["clipped"]<.01*held.size
          and r["clean"]["collisions_clean"]<=min(base["clean"]["collisions_clean"],other["clean"]["collisions_clean"])
          and all(r[m]["wrong_anchor"]<=min(base[m]["wrong_anchor"],other[m]["wrong_anchor"]) for m in ("jitter","drop")))
    return dict(seed=seed,physical_ticks=0,cal_rows=len(cal),held_rows=len(held),held_components=held.size,
                active_slots=3,bins_per_slot=20,scales={k:v.tolist() for k,v in scales.items()},metrics=results,gate=bool(gate))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));r=trial(core,seed,torch)
            assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
            out[str(seed)]=r
            print(seed,r["scales"],{k:{m:(v["mse"],v["wrong_anchor"],v["clipped"]) for m,v in x.items()} for k,x in r["metrics"].items()},r["gate"],flush=True)
            a.out.write_text(json.dumps(dict(scope="P119_actual_BPE_role_quantization",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
