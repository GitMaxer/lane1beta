"""Larger independent actual Flat BPE replication of persisted role scales."""
import argparse,json,random,time
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import numpy as np
from .scale_plan import CalibrationWitness,RoleScalePlan,encode,decode,_raster,BINS,D,SLOTS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..global_merge.native_memory_response import unit
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer

SEEDS=(10371,10373,10379)
CAL_PAIRS=(("Aria","Boris"),("Chloe","Derek"),("Elena","Felix"),("Gina","Hugo"),
           ("Ирина","Павел"),("Анна","Михаил"),("Ελένη","Νίκος"),("Μαρία","Γιάννης"),
           ("ليلى","عمر"),("سارة","كريم"),("美玲","大輔"),("花子","太郎"))
HELD_PAIRS=(("Amelia","Sebastian"),("Benjamin","Seraphina"),("Isabella","Theodore"),
            ("Maximilian","Annalise"),("Alessandro","Samantha"),("Frederick","Genevieve"),
            ("Виктория","Александр"),("Светлана","Дмитрий"),("Зоя","Лев"),("Ксения","Григорий"),
            ("Ειρήνη","Αλέξανδρος"),("Σοφία","Δημήτρης"),("Αναστασία","Πέτρος"),("Ιωάννα","Θεόδωρος"),
            ("نور","يوسف"),("مريم","حسن"),("هدى","إبراهيم"),("فاطمة","علي"),
            ("明子","健太"),("智子","拓海"),("雪梅","志遠"),("麗華","文博"),
            ("Zhi Wei","Mei Lin"),("Svetoslav","Alexandra"))
CAL_VERBS=("helped","greeted","noticed","admired")
HELD_VERBS=("reassured","examined","welcomed","applauded","remembered","understood")
MODES=("clean","jitter","drop")

def trial(core,seed,torch):
    def collect(pairs,verbs,tag):
        out=[];errors=[]
        for i,(a,b) in enumerate(pairs):
            for j,verb in enumerate(verbs):
                for reverse in (False,True):
                    try:text,v,sp,h=capture(core,b if reverse else a,a if reverse else b,verb,".")
                    except ValueError as ex:
                        errors.append(dict(pair=i,verb=j,reverse=reverse,reason=str(ex)));continue
                    first,second=[unit(v[x:y].mean(0,dtype=float)) for x,y in sp]
                    mid=unit(v[sp[0][1]:sp[1][0]].mean(0,dtype=float))
                    out.append(CalibrationWitness(h,f"{tag}-{i}-{j}-{int(reverse)}",tuple(map(tuple,(first,mid,second)))))
        assert len({w.source_sha for w in out})==len(out)
        return out,errors
    cal,ce=collect(CAL_PAIRS,CAL_VERBS,"cal");held,he=collect(HELD_PAIRS,HELD_VERBS,"held")
    assert not {r.source_sha for r in cal}&{r.source_sha for r in held}
    role=RoleScalePlan.fit(cal);assert RoleScalePlan.restore(role.snapshot())==role
    plans={"fixed":replace(role,scales=(.5,.5,.5)),"global":replace(role,scales=(max(role.scales),)*3),"role":role}
    data={name:[encode(p,r.vectors,r.source_sha,expected_plan=p.digest()) for r in held] for name,p in plans.items()}
    refusals={name:sum(v.status!="candidate" for v in rows) for name,rows in data.items()}
    common=[i for i in range(len(held)) if all(data[name][i].status=="candidate" for name in plans)]
    assert common
    raw=np.array([held[i].vectors for i in common],dtype="<f4")
    rng=np.random.default_rng(seed+80100);jitter=rng.integers(-1,2,size=raw.shape);keep=rng.random(raw.shape)>=.10
    timing={}
    results={}
    for name,p in plans.items():
        modes={};parity=0;native_time=0.;vec_time=0.
        codecs=[ThetaGammaSpikingPhaseMultiplexer(d_vec=D,n_gamma_slots=1,bins_per_gamma=BINS,value_scale=s) for s in p.scales]
        for mode in MODES:
            recovered=[];clips=0;events=0;failures=0
            for j,i in enumerate(common):
                src=held[i];receipt=data[name][i]
                r=np.frombuffer(receipt.data,dtype=np.uint8).reshape(SLOTS,BINS,D).copy();clips+=receipt.clipped
                if mode=="clean":
                    start=time.perf_counter();q,_=_raster(src.vectors,p.scales);vec_time+=time.perf_counter()-start
                    assert q==receipt.data
                    t0=time.perf_counter();native=[]
                    for k,c in enumerate(codecs):
                        n=c.ROLE_SLOT_NAMES[0]
                        rr,_=c.encode_roles_into_theta_spike_train({n:torch.tensor(src.vectors[k])})
                        native.append(rr.numpy().astype(np.uint8))
                    native_time+=time.perf_counter()-t0
                    assert np.array_equal(np.stack(native),r[:3])
                elif mode=="jitter":
                    for k in range(3):
                        t,n=np.where(r[k]);r[k]=0
                        r[k,np.clip(t+jitter[j,k,n],0,BINS-1),n]=1
                else:
                    for k in range(3):r[k,:,~keep[j,k]]=0
                events+=int(r.sum())
                dec=decode(p,r.tobytes(),expected_plan=p.digest())
                if dec.status!="candidate":
                    failures+=1;recovered.append(np.zeros((3,64),dtype=float));continue
                dec=np.asarray(dec.vectors,dtype="<f4");recovered.append(dec)
                # Compare exact native decoder even under same channel noise.
                for k,c in enumerate(codecs):
                    n=c.ROLE_SLOT_NAMES[0]
                    v=c.decode_roles_from_theta_spike_train(torch.tensor(r[k],dtype=torch.float32))[n]
                    assert np.array_equal(dec[k],v.numpy())
                parity+=1
            rec=np.array(recovered);diff=(rec.astype(float)-raw.astype(float))**2
            normed=np.array([[unit(v) if np.linalg.norm(v)>1e-12 else v for v in row] for row in rec])
            correct=wrong=ties=0;collisions=0
            for k in range(3):
                basis,idx=np.unique(raw[:,k],axis=0,return_inverse=True)
                sim=normed[:,k]@basis.T.astype(float)
                for j,v in enumerate(sim):
                    if np.sort(v)[-1]-np.sort(v)[-2]<=1e-12:ties+=1
                    elif int(np.argmax(v))==idx[j]:correct+=1
                    else:wrong+=1
                if mode=="clean":
                    unique=np.unique(np.stack([rec[np.flatnonzero(idx==j)[0],k] for j in range(len(basis))]),axis=0)
                    collisions+=len(basis)-len(unique)
            modes[mode]=dict(mse=float(diff.mean()),mean_cos=float(np.mean(np.sum(normed*raw,axis=-1))),
                            clips=clips,events=events,correct=correct,wrong=wrong,ties=ties,
                            decode_failures=failures,collisions=collisions if mode=="clean" else None)
        results[name]=modes
        timing[name]=dict(vectorized_raw_seconds=vec_time,native_three_encode_seconds=native_time,exact_parity_count=parity)
    # Adversarial drift/availability guard independent of held corpus.
    outlier=np.zeros((3,64));outlier[:,0]=1.
    assert encode(role,outlier,"f"*64,expected_plan=role.digest()).status=="out_of_support"
    clean=data["role"][common[0]];r=np.frombuffer(clean.data,dtype=np.uint8).reshape(SLOTS,BINS,D).copy()
    loss=r.copy();loss[0,:,:17]=0
    assert decode(role,loss.tobytes(),expected_plan=role.digest()).status=="insufficient_events"
    duplicate=r.copy();t=int(np.flatnonzero(duplicate[0,:,0])[0]);duplicate[0,(t+1)%BINS,0]=1
    assert decode(role,duplicate.tobytes(),expected_plan=role.digest()).status=="duplicate_event"
    rr=results["role"];g=results["global"];f=results["fixed"]
    coverage=len(common)/(len(held)+len(he))
    gate=(coverage>=.95 and rr["clean"]["mse"]<min(g["clean"]["mse"],f["clean"]["mse"])
          and all(rr[m]["wrong"]<=min(g[m]["wrong"],f[m]["wrong"]) and rr[m]["decode_failures"]==0 for m in MODES)
          and rr["clean"]["collisions"]<=min(g["clean"]["collisions"],f["clean"]["collisions"]))
    return dict(seed=seed,physical_ticks=0,cal_rows=len(cal),held_rows=len(held),boundary_errors={"cal":ce,"held":he},
                common_accepted=len(common),coverage=coverage,encode_refusals=refusals,evidence_pin=role.digest(),
                scales=role.scales,metrics=results,timing=timing,stress="pass",gate=bool(gate))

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
            print(seed,r["coverage"],r["encode_refusals"],r["scales"],{k:{m:(v["mse"],v["wrong"],v["decode_failures"]) for m,v in x.items()} for k,x in r["metrics"].items()},r["gate"],flush=True)
            a.out.write_text(json.dumps(dict(scope="P121_actual_multilingual_BPE_scale_plan",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
