"""Independent actual continuous cue, TRAIN rule and DEV choice reconstruction."""
import argparse,base64,json
from pathlib import Path
import numpy as np
import torch

def feature(r):
    raw=torch.tensor(r["cue"],dtype=torch.float32)
    assert list(raw.shape)==[128]
    split=float(raw.mean());b=(raw.numpy()>=split)
    assert b.astype(int).tolist()==r["raw_bits"]
    now=np.frombuffer(base64.b64decode(r["trajectory_fp32_base64"],validate=True),dtype="<f4").reshape(r["trajectory_shape"]).astype(float).reshape(-1,128)
    assert (now[-1]>0).astype(int).tolist()==r["actual_terminal_bits"]
    disagreement=(now>0)!=b;candidate=np.any(disagreement,axis=0)
    margin=now*np.where(b,-1.,1.);best=margin.max(0);freq=disagreement.mean(0);load=r["load"];bb=b.astype(float)
    cent=raw.double().numpy()-split;conf=cent/max(1e-12,float(np.sqrt((cent*cent).mean())))
    X=np.column_stack((bb,np.full_like(bb,load),np.full_like(bb,bb.mean()),margin[0],margin[-1],margin.mean(0),best,freq,
                       disagreement[0],disagreement[-1],np.full_like(bb,disagreement[0].mean()),np.full_like(bb,disagreement[-1].mean()),
                       np.full_like(bb,np.abs(now).mean()),best-best.mean(),freq*load,best*load,bb*best,conf,np.abs(conf)))
    assert np.flatnonzero(candidate).tolist()==r["candidate"]
    return b,X,candidate

def prepare(fixtures,which="capture"):
    result=[]
    for f in fixtures:
        bank=np.asarray(f["bank"],dtype=bool)
        for r in f[which]:
            b,X,c=feature(r["receipt"]);result.append((r,bank,b,X,c))
    return result

def metrics(rows,mean=None,scale=None,w=None,bias=0.,threshold=.5,enabled=False,actual=False,terminal=False):
    a=dict(bits=0,bit_correct=0,known=0,top1=0,unknown=0,unknown_high=0,selected=0)
    for r,bank,b,X,c in rows:
        mask=c&(((X-mean)/scale)@w+bias>threshold) if enabled else np.zeros_like(c)
        if terminal:
            assert not enabled and not actual
            bits=np.asarray(r["receipt"]["actual_terminal_bits"],dtype=bool)
        else:bits=b^mask
        if actual:
            assert np.flatnonzero(mask).tolist()==r["receipt"]["selected"] and bits.astype(int).tolist()==r["receipt"]["actual_out_bits"]
        s=(bank==bits).mean(-1);i=int(s.argmax());a["selected"]+=int(mask.sum())
        if r["known"]:
            a["known"]+=1;a["top1"]+=i==r["index"];a["bits"]+=len(bits);a["bit_correct"]+=int((bits==bank[r["index"]]).sum())
        else:a["unknown"]+=1;a["unknown_high"]+=float(s[i])>=.9
    return a
def audit(data):
    cohorts=[{f["seed"] for f in data[k]} for k in ("train","dev","test")]
    assert not any(cohorts[i]&cohorts[j] for i in range(3) for j in range(i))
    assert len({f["source_sha256"] for phase in ("train","dev","test") for f in data[phase]})==1
    train,dev,test=[prepare(data[k]) for k in ("train","dev","test")]
    xx=[];yy=[]
    for r,bank,b,X,c in train:
        if r["known"]:xx.append(X[c]);yy.append((b!=bank[r["index"]])[c])
    X=np.concatenate(xx);y=np.concatenate(yy).astype(float);assert len(X)==data["train_candidates"];train_count=len(X)
    mean=X.mean(0);sd=X.std(0);sd=np.where(sd>1e-10,sd,1.);z=(X-mean)/sd;bias=float(y.mean());raw=metrics(dev)
    assert raw==data["dev_raw"] and metrics(dev,terminal=True)==data["dev_terminal"];best=None;choices=[]
    for ridge in (.001,.01,.1):
        w=np.linalg.solve(z.T@z/len(X)+ridge*np.eye(X.shape[1]),z.T@(y-bias)/len(X))
        for threshold in (.5,.6,.7,.8,.9,1.,1.2,1.5,2.):
            a=metrics(dev,mean,sd,w,bias,threshold,True);choices.append(dict(ridge=ridge,threshold=threshold,metrics=a))
            if a["top1"]>=raw["top1"] and a["unknown_high"]<=raw["unknown_high"] and a["bit_correct"]>raw["bit_correct"]:
                key=(a["bit_correct"],a["top1"],-a["selected"],-ridge,-threshold)
                if best is None or key>best[0]:best=(key,ridge,threshold,w)
    assert choices==data["dev_candidates"]
    rule=data["rule"];assert abs(rule["intercept"]-bias)<1e-12;assert np.allclose(rule["mean"],mean,rtol=0,atol=1e-12) and np.allclose(rule["scale"],sd,rtol=0,atol=1e-12)
    if best is None:assert not rule["enabled"] and data["ridge"]==.001
    else:
        _,ridge,threshold,w=best
        assert rule["enabled"] and data["ridge"]==ridge and rule["threshold"]==threshold and np.allclose(rule["weights"],w,rtol=0,atol=1e-10)
    actual=prepare(data["test"],"guard")
    assert len(actual)==len(test) and metrics(test)==data["test_raw"] and metrics(test,terminal=True)==data["test_terminal"]
    for (r,bank,b,X,c),(s,bb,rb,Y,d) in zip(test,actual,strict=True):
        assert np.array_equal(bank,bb) and np.array_equal(b,rb) and np.array_equal(X,Y) and np.array_equal(c,d)
        assert r["input_sha256"]==s["input_sha256"] and r["receipt"]["source_sha256"]==s["receipt"]["source_sha256"]
    result=metrics(actual,np.asarray(rule["mean"]),np.asarray(rule["scale"]),np.asarray(rule["weights"]),rule["intercept"],rule["threshold"],rule["enabled"],True)
    assert result==data["test_guarded"]
    return dict(status="AUDITED_NATIVE_CONTINUOUS_CUE_GUARD",cohorts=[sorted(x) for x in cohorts],train_candidates=train_count,rule_enabled=rule["enabled"],ridge=data["ridge"],threshold=rule["threshold"],dev_raw=raw,dev_terminal=data["dev_terminal"],test_raw=data["test_raw"],test_terminal=data["test_terminal"],test_guarded=result,G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
