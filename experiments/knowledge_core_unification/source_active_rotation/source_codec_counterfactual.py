"""Actual native temporal codec component on archived Blue03M selected q.
A counterfactual codec-only transport, not historical mixture reconstruction,
not a new Flat owner, not a physical tick, not an actual native generation.
"""
import argparse,json,hashlib,gzip,base64
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from native_partial_chart_v4 import load,need,unit
from native_source_role_operator_v2 import verify_source as verify_blue_source,get_authorities,transform
from source_residual_observer import verify_source,Codec,CodecTape,Flat,pack,_TRANSMIT

BINDINGS=("scope_only","event_geometry")
def rawvec(t):
    b=base64.b64decode(t["b64"],validate=True)
    need(t["shape"]==[64] and t["dtype"]=="float32" and len(b)==256 and hashlib.sha256(b).hexdigest()==t["sha256"],"actual selected q bytes")
    return np.frombuffer(b,dtype="<f4").copy()
def tx(x):
    # Exact current Flat constructor defaults, pinned source.
    v=SimpleNamespace(temporal_codec=Codec(n_gamma_slots=1,bins_per_gamma=81,value_scale=.5),temporal_mode="normal")
    z=torch.from_numpy(x.copy())
    o=CodecTape(v,z)
    with o.scope():y=_TRANSMIT(v,z)
    r=o.finish(y)
    return y.detach().numpy().copy(),r
def T(x,a,b,mode):
    return transform(x.astype(np.float64),a,b,mode).astype(np.float32)
def cosplay(x,y):
    return float(unit(x.astype(np.float64))@unit(y.astype(np.float64)))
def run(path,mode):
    d,pins,ch,names,anc=load(path,mode);au,neg=get_authorities(path,pins,mode)
    sources={x["source"]:k for k,x in pins.items()};rows={}
    for ln in gzip.open(path,"rt"):
        r=json.loads(ln)
        if r["stage"]=="panel" and r["tag"]=="post-A":
            k=sources[r["key"]]
            if k[0]!=2:continue
            need(au[k]["key"]==r["key"],"exact source authority row")
            e=next(x for x in r["events"]if x["stage"]=="decoder_component"and x["pos"]==0)
            x=rawvec(e["q"]);y,tape=tx(x);rows[k]=(x,y,tape)
    need(len(rows)==16,"actual held source inventory")
    raw=[]
    for a in ch:
        for b in ch:
            if a==b:continue
            for n in names:
                k=(2,a,n);l=(2,b,n);x,y,tape=rows[k];xx,yy,t2=rows[l]
                xt=T(x,a,b,mode);yt=T(y,a,b,mode);direct,t3=tx(xt)
                raw.append(dict(mode=mode,source=a,destination=b,name=n,source_row=au[k]["row"],destination_row=au[l]["row"],source_q=pack(torch.from_numpy(x)),destination_q=pack(torch.from_numpy(xx)),codec_source=tape,codec_destination=t2,codec_transformed=t3,
                    raw_law_cos=cosplay(xt,xx),codec_law_cos=cosplay(yt,yy),commutator_max_abs=float(np.max(np.abs(yt-direct))),commutator_cos=cosplay(yt,direct),
                    commutator_bytes=yt.tobytes()==direct.tobytes(),commutator_exact_numeric=bool(np.array_equal(yt,direct)),source_codec_cos=cosplay(x,y)))
    return raw,neg
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("source",type=Path);p.add_argument("role_source",type=Path);p.add_argument("--raw",type=Path);a=p.parse_args()
    torch.set_num_threads(1);verify_source();verify_blue_source(a.source,a.role_source)
    raw=[];neg={}
    for m in BINDINGS:
        r,n=run(a.directory/(m+".jsonl.gz"),m);raw.extend(r);neg[m]=n
    s=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'for r in raw)
    print("RAW",len(raw),hashlib.sha256(s.encode()).hexdigest(),len(s))
    if a.raw is not None:
        with a.raw.open("x")as f:f.write(s)
    out={}
    for m in BINDINGS:
        rr=[r for r in raw if r["mode"]==m]
        out[m]=dict(n=len(rr),codec_only_actual_calls=16+len(rr),commutator_exact_bytes=sum(r["commutator_bytes"]for r in rr),commutator_exact_numeric=sum(r["commutator_exact_numeric"]for r in rr),max_commutator_abs=max(r["commutator_max_abs"]for r in rr),mean_commutator_cos=float(np.mean([r["commutator_cos"]for r in rr])),raw_law_cos=float(np.mean([r["raw_law_cos"]for r in rr])),codec_law_cos=float(np.mean([r["codec_law_cos"]for r in rr])),source_codec_cos=float(np.mean([r["source_codec_cos"]for r in rr])),negative_source_withheld=neg[m])
    print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
