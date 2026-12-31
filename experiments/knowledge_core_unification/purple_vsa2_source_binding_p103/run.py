"""Evaluate source BPE receipts only; no answer token or physical vector emitted."""
import argparse,gzip,hashlib,json,zipfile
import numpy as np
from .binding import learn,encode_pair,swap
from ..purple_vsa2_native_relation_p102.run import pairs

SEEDS=(9721,9731,9743)

def inputs(path):
    with zipfile.ZipFile(path) as z:
        prompt=json.loads(z.read("free.json"))["rows"]
        with gzip.GzipFile(fileobj=z.open("postA.native.jsonl.gz")) as f:
            start=json.loads(f.readline());rows={x["case"]:x for line in f if "actual" in (x:=json.loads(line))}
    assert not start["target_input"] and len(rows)==len(prompt)==75
    data=[]
    for r in prompt:
        actual=rows[r["case"]]["actual"]
        assert actual["verified"]
        assert actual["actual_prompt_encodings"][0]==r["prompt_ids"]
        a=next(e for e in actual["physical_source_events"] if e["stage"]=="stimulus_vector")
        assert a["ids"]==r["prompt_ids"]
        data.append(tuple(a["ids"]))
    return data

def evaluate(data,train,validate,held,strict,initial=False,hardened=True):
    model=learn([(data[i],data[j]) for i,j in train])
    if model is None:return dict(status="fit_refused")
    def check(pp):
        ok=0
        for i,j in pp:
            for a,b in ((i,j),(j,i)):
                p=model.parse(data[a],strict=strict,initial=initial,hardened=hardened)
                ok+=p is not None and p.swap()==data[b]
        return ok
    val=check(validate)
    if val!=2*len(validate):
        return dict(status="validation_refused",valid=val,total=2*len(validate))
    correct=check(held)
    result=dict(status="candidate",structural_correct=correct,n=2*len(held),
        codes={},unsupported=[model.parse(x,strict=strict,initial=initial,hardened=hardened) is not None for x in data[72:]])
    held_indices=sorted({i for pp in held for i in pp})
    for width in (64,256,512):
        for kind in ("distributed","bag","flat"):
            # Equal-coordinate flat comparator per role: D/2 each (total D).
            # D-wide bag/distributed process full token codes. The flat codec
            # uses the same structural parser and explicit role indices.
            d=width//2 if kind=="flat" else width
            metrics=dict(unique=0,ties=0,wrong=0,refused=0,n=0,max_abs_error=0.,involution_error=0.)
            for seed in SEEDS:
                codes={i:encode_pair(p,d,seed,kind) for i in held_indices
                       if (p:=model.parse(data[i],strict=strict,initial=initial,hardened=hardened)) is not None}
                for p,q in held:
                    for i,j in ((p,q),(q,p)):
                        metrics["n"]+=1
                        if i not in codes or j not in codes:
                            metrics["refused"]+=1;continue
                        v=swap(codes[i],d,seed,kind)
                        metrics["max_abs_error"]=max(metrics["max_abs_error"],float(np.max(np.abs(v-codes[j]))))
                        metrics["involution_error"]=max(metrics["involution_error"],float(np.max(np.abs(swap(v,d,seed,kind)-codes[i]))))
                        distances={a:float(np.sum((v-z)**2)) for a,z in codes.items()}
                        best=min(distances.values())
                        winners=[a for a,r in distances.items() if r-best<=1e-12]
                        label="ties" if len(winners)>1 else "unique" if winners[0]==j else "wrong"
                        metrics[label]+=1
            result["codes"][f"{width}:{kind}"]=metrics
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("archive");p.add_argument("--initial",action="store_true");p.add_argument("--framed",action="store_true");a=p.parse_args()
    data=inputs(a.archive);report={"code_seeds":SEEDS,"folds":[],"template_folds":[],"null_fit":{}}
    for g in range(4):
        v=(g+1)%4;fit=[i for i in range(4) if i not in (g,v)]
        tr=[p for f in fit for p in pairs(f,"order")];va=pairs(v,"order");held=pairs(g,"order")
        report["folds"].append({"held":g,"fit":fit,"validate":v,
            "strict":evaluate(data,tr,va,held,True,a.initial,not (a.framed or a.initial)),"relaxed":evaluate(data,tr,va,held,False,a.initial,not (a.framed or a.initial))})
        count=0
        for seed in range(16):
            rng=np.random.default_rng(974011+g*97+seed)
            bad=[]
            for f in fit:
                pp=pairs(f,"order");ys=rng.permutation([j for _,j in pp])
                bad.extend((i,int(j)) for (i,_),j in zip(pp,ys,strict=True))
            count+=learn([(data[i],data[j]) for i,j in bad]) is not None
        report["null_fit"][str(g)]=count
        # Entire wrapper template absent in fit and validation, evaluated
        # only on held group with that unseen template. Still exposed data.
        for t in range(3):
            selection=lambda p:p[0]%3==t
            tmtr=[p for p in tr if not selection(p)]
            tmva=[p for p in va if not selection(p)]
            tmheld=[p for p in held if selection(p)]
            report["template_folds"].append(dict(held=g,template=t,
                strict=evaluate(data,tmtr,tmva,tmheld,True,a.initial,not (a.framed or a.initial)),
                relaxed=evaluate(data,tmtr,tmva,tmheld,False,a.initial,not (a.framed or a.initial))))
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__":main()
