"""Nonphysical secondary diagnostic over exact CXLVI held native receipts."""
import argparse,gzip,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with gzip.open(a.raw,"rt") as s:raw=json.load(s)
    stats=defaultdict(Counter);cuts=defaultdict(Counter)
    for f in raw["held"]:
        bank=[int.from_bytes(np.packbits(np.asarray(r["writer_code"])>0).tobytes(),"big") for r in f["anchors"]]
        width=len(f["anchors"][0]["writer_code"]);mask=(1<<width)-1
        for mode,arm in f["arms"].items():
            for i,(q,r) in enumerate(zip(f["panel"],arm["retention"]["rows"],strict=True)):
                native=int(r["ca3_bits"],16);cue=int(r["raw_bits"],16)
                label=q["label"];group="novel" if label<0 else "old" if label<8 else "new"
                if "ablation" in arm:
                    other=arm["ablation"]["rows"][i]
                    v=cuts[(mode,group)]
                    changed_dg=r["dg_indices"]!=other["dg_indices"]
                    changed_ca3=r["actual_ca3_sha256"]!=other["actual_ca3_sha256"]
                    assert changed_dg or not changed_ca3
                    v["n"]+=1;v["dg_changed"]+=changed_dg;v["ca3_changed"]+=changed_ca3
                for candidate,value in (("native",native),("invert",native^mask),
                                       ("cue_oriented",native^mask if (native^cue).bit_count()>width/2 else native),
                                       ("raw",cue)):
                    scores=[width-(value^k).bit_count() for k in bank];rank=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
                    p,n=rank[:2];top=p if scores[p]>scores[n] else -1
                    v=stats[(mode,candidate,group)];v["n"]+=1
                    if label>=0:
                        v["bit"]+=scores[label];v["correct"]+=top==label;v["wrong"]+=top>=0 and top!=label
                    else:v["unknown"]+=top>=0
                    if top>=0 and scores[p]>=112 and scores[p]-scores[n]>=24:
                        v["guard_correct"]+=top==label;v["guard_wrong"]+=label>=0 and top!=label;v["guard_novel"]+=label<0
    result=dict(raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
      statistics=[dict(mode=k[0],candidate=k[1],group=k[2],**v) for k,v in stats.items()],
      causal_ablation=[dict(mode=k[0],group=k[1],**v) for k,v in cuts.items()],additional_physical_ticks=0)
    with a.out.open("x") as s:json.dump(result,s,separators=(",",":"),allow_nan=False)
    print(result["causal_ablation"])
if __name__=="__main__":main()
