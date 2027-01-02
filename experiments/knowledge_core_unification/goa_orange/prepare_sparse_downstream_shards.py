"""Separate actual downstream observed source from held target audit.

Uses pinned CSA18 WISDM shards: downstream FIT2/CAL2, actual held
intermediate descriptor as observed source, target withheld until every
sparse/dense source prediction is committed. No raw→intermediate
inference or unknown complement filling.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA

def prepare(source,out):
    old=json.loads((source/"manifest.json").read_bytes())
    if old["descriptor_sha"]!=DESCRIPTOR_SHA or old["version"]!="goa.wisdm-chain-shards.v1":raise ValueError("pinned prior manifest")
    out.mkdir(parents=True,exist_ok=True);cases=[]
    for meta in old["cases"]:
        pp=source/meta["public"];ap=source/meta["audit"]
        if file_hash(pp)!=meta["public_sha"]or file_hash(ap)!=meta["audit_sha"]:raise ValueError("pinned prior shards")
        with np.load(pp,allow_pickle=False)as z:
            public={k:z[k]for k in z.files if k.startswith("fit2_")or k.startswith("cal2_")or k in ("held_id","held_g","held_act")}
        with np.load(ap,allow_pickle=False)as z:
            for k in ("id","g","act"):assert np.array_equal(public["held_"+k],z["held_"+k])
            public["held_x"]=z["held_mid"]
            audit={k:z[k]for k in ("held_id","held_g","held_act","held_y")}
        name=f'{meta["seed"]}-{meta["source"]}'
        op=out/(name+"-observed-source.npz");oa=out/(name+"-target-audit.npz")
        np.savez_compressed(op,**public);np.savez_compressed(oa,**audit)
        cases.append(dict(seed=meta["seed"],source=meta["source"],target=meta["target"],
            known_activities=meta["known_activities"],fit=meta["fit2"],cal=meta["cal2"],held=meta["held"],
            public=op.name,public_sha=file_hash(op),audit=oa.name,audit_sha=file_hash(oa)))
    m=dict(version="goa.sparse-downstream-shards.v1",descriptor_sha=DESCRIPTOR_SHA,cases=cases)
    (out/"manifest.json").write_text(json.dumps(m,sort_keys=True,indent=2)+"\n")
    return m

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    print(json.dumps(dict(cases=len(prepare(a.source,a.out)["cases"]))))
