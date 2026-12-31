"""Actual Flat input-only signed-factor geometry diagnostic."""
import argparse,json,random
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_concordance_p112.native import FIT,CAL,HELD,STATES,unit
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10321,10331,10333)
TRAIN=FIT[:3]
NEW=(HELD[0],HELD[1])
# Recombination/new contexts preserve known lexemes, not exact sentences.
TEMPLATES=("The trend is {}; warning is {}.",
           "The recorded progression is {} and concern is {}.",
           "The warning is {} while trend remains {}.",
           "Current instrument report: trend {}; alert {}.")
# Template 2 reverses the order, with independently attested span identity.
NEG=(("violet","square"),("wooden","circular"),("marble","triangle"),("paper","yellow"))

def observations(core,family,state,template):
    _,a,b=family
    terms=(a[(state[0]+1)//2],b[(state[1]+1)//2])
    text=TEMPLATES[template].format(*(terms[::-1] if template==2 else terms))
    ids=tuple(core.encode_text(text));views=[]
    for term in terms:
        seq=tuple(core.encode_text(term));hits=[i for i in range(len(ids)-len(seq)+1) if ids[i:i+len(seq)]==seq]
        if len(hits)!=1:raise ValueError("externally attested span is not unique")
        i=hits[0];v=[core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids[i:i+len(seq)]]
        views.append(unit(np.mean(v,axis=0,dtype=float)))
    return unit(core.compute_stimulus_vec64(list(ids)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)),np.stack(views),sha256(text.encode()).hexdigest()

def ridge(X,y):
    # dual form bounded by number of independent observations
    X=np.asarray(X);y=np.asarray(y)
    return X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),y)

def result(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def get(families,templates,states):
        rows=[]
        for i,f in enumerate(families):
            for t in templates:
                for s in states:
                    w,v,h=observations(core,f,s,t);rows.append((i,t,s,w,v,h))
        return rows
    fit=get(TRAIN,(0,),STATES[:3]);cal=get(TRAIN,(1,),STATES[:3])
    held=get(TRAIN,(2,3),STATES)
    novel=get(NEW,(2,3),STATES)
    xp=np.array([r[3] for r in fit]);y=np.array([r[2] for r in fit]);vl=np.array([r[4] for r in fit])
    # Each signed contrast is estimated at one value of the other factor:
    # s00→s10 and s00→s01. No ++ source in fit.
    directions=[]
    for axis,idx in ((0,2),(1,1)):
        directions.append(unit(np.mean([vl[3*i+idx,axis]-vl[3*i,axis] for i in range(3)],axis=0)))
    directions=np.array(directions)
    params={"whole_ridge":ridge(xp,y),"span_ridge":np.stack([ridge(vl[:,i,:],y[:,i]) for i in range(2)]),
            "signed_pair":directions}
    # Independent anchors; both signs observed, exact factor is baseline,
    # no held conjunction lookup.
    anchors=[{} for _ in range(2)]
    for r in fit:
        for i in range(2):
            k=r[4][i].tobytes();anchors[i].setdefault(k,set()).add(r[2][i])
    def scores(r):
        _,_,_,w,v,_=r
        return {"whole_ridge":w@params["whole_ridge"],"span_ridge":(v*params["span_ridge"]).sum(1),
                "signed_pair":(v*params["signed_pair"]).sum(1)}
    # Common calibration based on known correct signs; both axes assessed
    # independently. Source signs are not used in held scoring.
    thresholds={}
    for mode in params:
        scores_cal=np.array([scores(r)[mode]*np.array(r[2]) for r in cal])
        thresholds[mode]=np.maximum(1e-8,np.min(np.where(scores_cal>0,scores_cal,np.inf),axis=0))
    def assess(rows,negative=False):
        counts={m:Counter() for m in (*params,"exact_span")}
        for r in rows:
            truth=r[2]
            for mode,z in scores(r).items():
                pred=tuple(int(np.sign(x)) for x in z)
                if np.any(np.abs(z)<thresholds[mode]):tag="refused"
                elif negative:tag="wrong_accepted"
                else:tag="correct" if pred==truth else "wrong_accepted"
                counts[mode][tag]+=1
            q=[anchors[i].get(r[4][i].tobytes(),set()) for i in range(2)]
            tag="refused" if any(len(z)!=1 for z in q) else ("wrong_accepted" if negative or tuple(next(iter(z)) for z in q)!=truth else "correct")
            counts["exact_span"][tag]+=1
        return {k:dict(v) for k,v in counts.items()}
    negatives=[]
    for i,(a,b) in enumerate(NEG):
        fam=("",(a,a),(b,b))
        for t in (2,3):
            w,v,h=observations(core,fam,(-1,-1),t);negatives.append((i,t,(-1,-1),w,v,h))
    # CCGP geometry (no threshold, diagnostic): fit signed direction on
    # other-factor=-1/cal-known lexical pairs, test (+1) contrast on held.
    parallel={mode:[[],[]] for mode in ("whole","local")}
    for rows in (held,novel):
        for i in range(len(rows)//4):
            group=rows[i*4:i*4+4]
            for axis,ix in ((0,2),(1,1)):
                for mode in parallel:
                    arr=np.stack([r[3] if mode=="whole" else r[4][axis] for r in group])
                    a,b=arr[ix]-arr[0],arr[3]-arr[3-ix]
                    if np.linalg.norm(a)>1e-12 and np.linalg.norm(b)>1e-12:
                        parallel[mode][axis].append(float(unit(a)@unit(b)))
    known=assess(held);unseen=assess(novel);bad=assess(negatives,True)
    # Pre-registered axis-wise CCGP counts were omitted in the first
    # aggregate export. Deterministic all-seed re-evaluation, no model change.
    ccgp={}
    for label,rows in (("known",held),("novel",novel)):
        ccgp[label]={m:[Counter(),Counter()] for m in params}
        for r in rows:
            for axis in (0,1):
                if r[2][1-axis]!=1:continue
                for m,z in scores(r).items():
                    c=ccgp[label][m][axis];v=float(z[axis])
                    c["n"]+=1
                    if int(np.sign(v))==r[2][axis]:c["ungated_correct"]+=1
                    if abs(v)<thresholds[m][axis]:c["refused"]+=1
                    elif int(np.sign(v))==r[2][axis]:c["correct"]+=1
                    else:c["wrong"]+=1
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,fit=len(fit),cal=len(cal),known=len(held),novel=len(novel),
                fit_cal_source_disjoint=len({r[-1] for r in fit+cal})==len(fit+cal),
                known_results=known,held_fourth=assess([r for r in held if r[2]==STATES[3]]),
                novel_results=unseen,negative_results=bad,thresholds={k:v.tolist() for k,v in thresholds.items()},
                axis_ccgp=ccgp,parallelism_median={k:[float(np.median(v)) for v in x] for k,x in parallel.items()},
                gates={m:bool(unseen[m].get("correct",0)>=12 and not bad[m].get("wrong_accepted",0) and known[m].get("correct",0)==len(held)) for m in params})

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
            r=result(core,seed);out[str(seed)]=r;print(r,flush=True)
            a.out.write_text(json.dumps(dict(scope="P117_actual_Flat_input_only_contrast_geometry",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
