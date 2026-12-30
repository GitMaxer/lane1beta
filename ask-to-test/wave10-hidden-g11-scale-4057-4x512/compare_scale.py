#!/usr/bin/env python3
"""Same seed/cohort causal shape comparison from two actual raw receipts."""
import argparse,collections,hashlib,json,gzip
from pathlib import Path
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def unpack(path):
    op=gzip.open if path.suffix==".gz"else open;h=hashlib.sha256();start=None;terminal=None;rows={};writes={}
    with op(path,"rb")as f:
        for l in f:
            if not l.strip():continue
            h.update(l);r=json.loads(l)
            if r["stage"]=="start":start=r
            elif r["stage"]=="terminal":terminal=r
            elif r["stage"]=="ca3_write":writes[(r["arm"],r["wave"],r["lesson"])]=dict(key=r["key"],q=r["q"]["sha256"],sdr=r["sdr_after"]["sha256"],pole=r["pole_after"]["sha256"],selected=r["selected"])
            elif r["stage"]=="panel":
                ev=r["events"];f=r["ranks"][0]if r["ranks"]else None
                raw=next((x for x in ev if x["stage"]=="raw_query"),None)
                ca=next((x for x in ev if x["stage"]=="ca3_cleanup"),None)
                sel=next((x for x in ev if x["stage"]=="selected_query"),None)
                comp=next((x for x in ev if x["stage"]=="decoder_component"and x["pos"]==0),None)
                phys=[e for e in ev if e["stage"]=="physical"]
                phys0=[e for e in phys if e["position"]==0 and not e["prep"]]
                z=phys0[-1]if phys0 else None
                def H(t):return t["sha256"]if t else None
                rows[(r["arm"],r["tag"],r["key"])]=dict(expected=r["expected"],exact=r["exact"],decisions=r["actual"]["decision_ids"],winner=f["winner"]if f and f["eventful"]else None,
                  full_first_score= f["score_f32_sha256"]if f and f["eventful"]else None,first_eventful=bool(f and f["eventful"]),
                  raw_query=H(raw["vector"])if raw else None,actual_ca3_q=H(ca["q"])if ca else None,ca3_sdr=H(ca["sdr"])if ca else None,
                  cleanup_pole=H(ca["pole"])if ca else None,selected_q=H(sel["q"])if sel else None,first_presented=H(comp["presented"])if comp else None,first_read=H(comp["read"])if comp else None,
                  actual_last_physical_input=H(z["input"])if z else None,spike_shape=z["spikes"]["shape"]if z and z["spikes"]else None,
                  mesh_shape=z["mesh"]["shape"]if z and z["mesh"]else None,ticks=len(phys),owner=r["owner_after"],W=r["W_after"])
    req(start and terminal and terminal["status"]=="COMPLETE","full scale/base actual receipts")
    return start,terminal,rows,writes,h.hexdigest()
def compare(base,scale):
    a,at,x,wx,ha=unpack(base);b,bt,y,wy,hb=unpack(scale)
    req(a["seed"]==b["seed"]==4057 and a["cases"]==b["cases"]and a["source_witnesses"]==b["source_witnesses"],"exact same observed source and teacher inventory at both shapes")
    req(a["owner"]!=b["owner"]and b["scale_layout"]["width"]==512,"fresh scale owner and verified shape")
    req(set(x)==set(y)and set(wx)==set(wy),"same actual free and training inventory")
    metrics={};wm={}
    for arm in a["arms"]:
        for tag in ("pre","post","unknown"):
            k=[k for k in x if k[:2]==(arm,tag)];p=[(x[k1],y[k1],k1[-1])for k1 in k]
            req(all(u["expected"]==v["expected"]for u,v,_ in p),"same actual target across shapes")
            fields=("raw_query","actual_ca3_q","ca3_sdr","cleanup_pole","selected_q","first_presented","first_read","full_first_score","actual_last_physical_input","ticks","decisions","winner","exact")
            metrics[f"{arm}/{tag}"]=dict(n=len(p),paired={f:dict(valid=sum(u[f]is not None and v[f]is not None for u,v,_ in p),exact_equal=sum(u[f]is not None and v[f]is not None and u[f]==v[f]for u,v,_ in p))for f in fields},
                changed_winners=[dict(key=k1,expected=u["expected"],base=u["winner"],scale=v["winner"],base_exact=u["exact"],scale_exact=v["exact"])for u,v,k1 in p if u["winner"]!=v["winner"]],
                base_ticks=sum(u["ticks"]for u,v,k1 in p),scale_ticks=sum(v["ticks"]for u,v,k1 in p))
        p=[(wx[k],wy[k])for k in wx if k[0]==arm]
        req(all(u["key"]==v["key"]for u,v in p),"same native teacher source schedule")
        wm[arm]=dict(n=len(p),same_actual_query=sum(u["q"]==v["q"]for u,v in p),same_actual_sdr_after=sum(u["sdr"]==v["sdr"]for u,v in p),same_pole_after=sum(u["pole"]==v["pole"]for u,v in p),same_selected_row=sum(u["selected"]==v["selected"]for u,v in p))
    return dict(seed=4057,base_shape=[4,256],scale_shape=[4,512],base_raw_sha=ha,scale_raw_sha=hb,source_teacher_witness_exact_equal=True,owners_distinct=True,initial_W_equal=a["W"]==b["W"],base_initial_W=a["W"],scale_initial_W=b["W"],base_terminal=at,scale_terminal=bt,
                panel_comparison=metrics,training_write_comparison=wm,limits="same source/seed shape intervention; dimensional initialization necessarily changes, physical shapes not directly comparable. Hash changes identify actual observed differentiation, not biological causal proof.")
def main():
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("scale",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=compare(a.base,a.scale)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,indent=2,allow_nan=False)
    print(json.dumps({k:v["paired"]for k,v in res["panel_comparison"].items()if "/post" in k},indent=2))
if __name__=="__main__":main()
