"""Actual post-codec Blue03M source rotation geometry only, no native replay."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
import numpy as np
from native_partial_chart_v4 import load,need,unit
from native_source_role_operator_v2 import verify_source,get_authorities,transform
from native_source_active_rotation import rotate_all,MODES
BINDINGS=("scope_only","event_geometry")
def rawvec(t):
    b=base64.b64decode(t["b64"],validate=True)
    need(t["shape"]==[64] and t["dtype"]=="float32" and len(b)==256 and hashlib.sha256(b).hexdigest()==t["sha256"],"exact raw64")
    return np.frombuffer(b,dtype='<f4').copy()
def tests():
    rng=np.random.default_rng(4519);x=rng.standard_normal(64).astype(np.float32);q=rng.standard_normal(64).astype(np.float32)
    for role in ("giver","receiver"):
        a=rotate_all(x,q,role,observed_source=True);need(a.status=="candidate"and a.vectors[0]is x and not a.execution_permitted,"bounded pure proposal")
        z=rotate_all(x,q,role,observed_source=False);need(all(v is x for v in z.vectors),"unqualified exact no-op")
        zero=np.zeros_like(x);z=rotate_all(zero,q,role,observed_source=True);need(z.status=="no_active_support","zero")
    for v in (x.astype(np.float64),x[:63],x*np.float32(np.nan)):
        try:rotate_all(v,q,"giver",observed_source=True)
        except ValueError:pass
        else:raise AssertionError("malformed")
    zero=np.zeros(64,np.float32);zero[0]=1;need(rotate_all(zero,zero,"giver",observed_source=True).status=="degenerate_tangent","exact aligned no-op")
    return 7
def experiment(path,binding):
    d,pins,ch,names,anc=load(path,binding);au,neg=get_authorities(path,pins,binding)
    source={v["source"]:k for k,v in pins.items()};rows={};raw=[];mismatches=0
    with gzip.open(path,"rt")as f:
        for ln in f:
            a=json.loads(ln)
            if a["stage"]!="panel"or a["tag"]!="post-A":continue
            k=source[a["key"]];need(au[k]["key"]==a["key"],"exact source authority")
            e=next(x for x in a["events"]if x["stage"]=="decoder_component" and x["pos"]==0)
            p=[x for x in a["events"]if x["stage"]=="physical" and x["position"]==0]
            need(p and p[-1]["tick"]==e["tick"],"actual physical frames")
            mismatches+=sum(x["input"]["sha256"]!=e["presented"]["sha256"] for x in p)
            need(all(x["input"]["sha256"]==e["presented"]["sha256"]for x in p),"actual presented is physical input")
            q=rawvec(e["q"]);x=rawvec(e["presented"])
            z=rotate_all(x,q,k[1][0],observed_source=True)
            rows[k]=dict(vectors=z.vectors,status=z.status)
            raw.append(dict(binding=binding,key=a["key"],source=k,role=k[1][0],source_row=au[k]["row"],q_pin=e["q"]["sha256"],physical_input_pin=e["presented"]["sha256"],frames=len(p),phase=z.status,actual_angle=z.requested_angle,diagnostics=z.diagnostics,post_codec_only=True,execution_permitted=False))
    need(len(rows)==48,"all source rows")
    out={}
    for mode_i,mode in enumerate(MODES):
        correct=0;vals=[];raw_cos=[];canonical=[];pairs=0
        for a in ch:
            for b in ch:
                if a==b:continue
                Y=np.stack([unit(rows[0,b,n]["vectors"][mode_i].astype(np.float64))for n in names])
                for i,n in enumerate(names):
                    x=unit(rows[2,a,n]["vectors"][mode_i].astype(np.float64));y=unit(rows[2,b,n]["vectors"][mode_i].astype(np.float64))
                    transport=transform(x,a,b,binding);s=Y@transport
                    correct+=bool(s[i]>np.max(np.delete(s,i)));vals.append(float(transport@y));raw_cos.append(float(x@y));pairs+=1
        out[mode]=dict(pairs=pairs,law_correct=correct,law_cos=float(np.mean(vals)),law_min=float(np.min(vals)),raw_cos=float(np.mean(raw_cos)))
    controls=[r for r in raw if r["phase"]=="candidate"]
    return dict(binding=binding,qualified=len(controls),total=len(raw),actual_frame_count=sum(r["frames"]for r in raw),input_sha_mismatches=mismatches,negative_source_withheld=neg,
                mean_anchor_cos={m:float(np.mean([next(z["anchor_cos"]for z in r["diagnostics"]if z["mode"]==m)for r in controls]))for m in MODES[1:]},
                mean_previous_cos=float(np.mean([r["diagnostics"][0]["prior_cos"]for r in controls])),
                max_represented_dose_spread=max(max(z["distance"]for z in r["diagnostics"])-min(z["distance"]for z in r["diagnostics"])for r in controls),geometry=out),raw
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("source",type=Path);p.add_argument("role_source",type=Path);p.add_argument("--raw",type=Path);a=p.parse_args()
    verify_source(a.source,a.role_source);print("controls",tests())
    result={};raw=[]
    for b in BINDINGS:
        result[b],r=experiment(a.directory/(b+".jsonl.gz"),b);raw.extend(r)
    s=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'for r in raw)
    print("RAW",len(raw),hashlib.sha256(s.encode()).hexdigest(),len(s))
    if a.raw is not None:
        with a.raw.open("x")as f:f.write(s)
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
