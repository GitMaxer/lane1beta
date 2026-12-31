"""Matched physical semantic-vs-recoded-sham control on isolated spike path.

Only already qualified current A/B trajectories; independent external cue
samples for fit/calibration/held diagnostic. Same source information,
energy proxy, active facet mask, orthogonal cue angle and receiver Θ.
This is OFFLINE readout recognition, not learned native decoder/generation.
"""
from pathlib import Path
import argparse,json
from statistics import median
import numpy as np
from ..hkb.superposition import basis
from .native_m_read import physiology
from .benchmark_native_m_read import source_world

GAINS=(.35,.75)
RECEIVERS=(18151,18169)


def sham(z,seed):
    h=basis(len(z))[:,:192]
    p=(h.T@z).reshape(64,3)
    # Fixed independent cyclic pole shifts, preserves every facet's
    # supported/unknown mask and simplex norms; no label-dependent transform.
    rng=np.random.default_rng(seed+77113)
    q=np.stack([np.roll(row,int(rng.integers(1,3))) for row in p])
    result=h@q.ravel()
    assert abs(np.linalg.norm(z)-np.linalg.norm(result))<1e-10
    return result


def drive(view,z,gain):
    cue=np.asarray(view,float);cue/=np.linalg.norm(cue)
    lifted=basis(len(z))[:,192:256]@cue
    if np.linalg.norm(z)>1e-12:lifted+=gain*z/np.linalg.norm(z)
    return cue,lifted/np.linalg.norm(lifted)


def diagnostic(features,labels,groups):
    x=np.asarray(features,float);y=np.asarray(labels);g=np.asarray(groups)
    fit=g<6;cal=(g>=6)&(g<8);test=g>=8
    centers=[x[fit&(y==k)].mean(0) for k in (0,1)]
    dist=np.column_stack([np.sum((x-u)**2,axis=1) for u in centers])
    pred=dist.argmin(1);margin=np.abs(dist[:,0]-dist[:,1])
    good=margin[cal&(pred==y)&(margin>1e-12)]
    wrong=margin[cal&(pred!=y)]
    valid=[v for v in good if all(v>b+1e-12 for b in wrong)]
    threshold=min(valid) if valid else float("inf")
    admitted=(margin>=threshold-1e-12)&(margin>1e-12)
    return dict(correct=int(np.sum(test&admitted&(pred==y))),wrong=int(np.sum(test&admitted&(pred!=y))),
                refused=int(np.sum(test&~admitted)),cal_correct=int(np.sum(cal&admitted&(pred==y))),
                cal_wrong=int(np.sum(cal&admitted&(pred!=y))),threshold=float(threshold) if np.isfinite(threshold) else None)


def run(variants,seed,width,source_seed,gain,centered=False):
    feats={a:{k:[] for k in ("spike_timing","spike_counts","mesh")} for a in ("bound","sham","cue_only")}
    y=[];groups=[];pins=None
    for i,(view,a,b) in enumerate(variants[:16]):
        for label,z in enumerate((a,b)):
            y.append(label);groups.append(i)
            recoded=sham(z,seed)
            for name,signal in (("bound",z),("sham",recoded),("cue_only",np.zeros_like(z))):
                cue,x=drive(view,signal,gain)
                if name=="sham":
                    c,orig=drive(view,z,gain);lifted=basis(width)[:,192:256]@cue
                    assert np.allclose(np.dot(x,lifted),np.dot(orig,lifted),atol=1e-10)
                    assert np.allclose(np.linalg.norm(x),np.linalg.norm(orig),atol=1e-10)
                r=physiology(cue,x,seed,12.,ticks=32,centered=centered)
                if pins is None:pins=(r["weight_pins"],r["initial_pins"])
                assert pins==(r["weight_pins"],r["initial_pins"])
                spikes=r["spikes"][:,1,0,:]
                feats[name]["spike_timing"].append(spikes.ravel())
                feats[name]["spike_counts"].append(spikes.sum(0))
                feats[name]["mesh"].append(r["mesh"].ravel())
    out={name:{k:diagnostic(v,y,groups) for k,v in values.items()} for name,values in feats.items()}
    assert all(v["wrong"]==v["correct"]==0 for v in out["cue_only"].values())
    return dict(seed=seed,width=width,source_seed=source_seed,gain=gain,amplitude=12.,centered=centered,
                views=len(variants[:16]),fit_views=6,cal_views=2,held_views=len(variants[:16])-8,
                ticks=len(y)*3*32,results=out)

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--centered",action="store_true");cli.add_argument("--receivers",type=int,nargs="+",default=RECEIVERS);a=cli.parse_args()
    import torch
    torch.set_num_threads(1)
    panels=[]
    for source_seed,width in ((2046,256),(2048,512)):
        _,_,_,variants,rejected=source_world(source_seed,width,extra_views=24)
        assert len(variants)>=16,(len(variants),rejected)
        for seed in a.receivers:
            for gain in GAINS:
                p=run(variants,seed,width,source_seed,gain,centered=a.centered)|{"qualified_views":len(variants),"rejected_views":rejected}
                panels.append(p);print(source_seed,width,seed,gain,p["results"],flush=True)
    a.out.write_text(json.dumps(dict(scope="isolated_native_matched_pole_recoding_equal_energy_angle_held_offline_diagnostic",
                                     panels=panels),indent=2,sort_keys=True)+"\n")
