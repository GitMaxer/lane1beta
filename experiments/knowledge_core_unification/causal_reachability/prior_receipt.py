"""Read-only pinned RFC22 CI artifact verification, not new native evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

PINSHA="730787cf5279f84ad4d0097fb73fb41b31f6c7dadbb768c1c800dd9029d555fe"


def verify(path):
    if path.stat().st_size>10_000_000:raise ValueError("archive size cap")
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if sha!=PINSHA:raise ValueError("unexpected prior archive digest")
    with zipfile.ZipFile(path) as z:
        info=z.getinfo("rfc22-component.json")
        if info.file_size>10_000_000:raise ValueError("report size cap")
        r=json.loads(z.read(info))
    axes=[];refs=[];allarms=[]
    for s,rr in r["raw"].items():
        if "off" in rr:
            off=rr["off"];allarms.extend([off,rr["repeat"],*[t for a in rr["axes"] for t in a],*rr["references"].values()])
            axes.extend((off,t) for a in rr["axes"] for t in a)
            refs.extend((off,t) for t in rr["references"].values())
        else:
            for a in rr.values():
                refs.append((a["off"],a["reference"]));allarms.extend(a.values())
    def pair(rows):
        return {"count":len(rows),"end_digest_changed":sum(a["end"]!=b["end"] for a,b in rows),
                "mesh_changed":sum(not np.array_equal(a["mesh"],b["mesh"]) for a,b in rows)}
    out={"archive_sha256":sha,"scope":"prior RFC22 actual receipt, not RFC23 native effect",
         "arms":len(allarms),"physical_ticks":sum(len(a["ticks"]) for a in allarms),
         "restored":sum(a["anchor"]==a["restored"] for a in allarms),"axis":pair(axes),"reference":pair(refs),
         "rank":r["checkpoint"]["payload"]["response_rank"],"qualification":r["component_consolidation"]}
    if (out["arms"],out["physical_ticks"],out["restored"],out["rank"],out["qualification"])!=(144,432,144,0,False):
        raise ValueError("prior report inventory")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--out",type=Path);a=p.parse_args()
    r=verify(a.archive);print(json.dumps(r,indent=2))
    if a.out:a.out.write_text(json.dumps(r,indent=2))
