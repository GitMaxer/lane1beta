#!/usr/bin/env python3
"""Independent source-qualified identity receipts + actual native audit."""
import argparse,collections,hashlib,gzip,json
from pathlib import Path
import numpy as np
import audit_native_v2 as base
from identity_source_panel import parse
from typed_geometry import code

def run(path):
    base.parse=parse
    result=base.run(path)
    f=gzip.open(path,"rt")if str(path).endswith(".gz")else open(path)
    with f:rows=[json.loads(l)for l in f if l.strip()]
    start=rows[0];seed=start["seed"];source={x["source"]:x for x in start["sources"]}
    receipts=[]
    for r in rows:
        if r["stage"]=="hmce_begin":receipts.append(r)
        elif r["stage"]=="panel":receipts.extend(x for x in r["geometry"]if x["stage"]=="hmce_begin")
    tags=collections.defaultdict(set);aliases=collections.defaultdict(set);literals=collections.defaultdict(set);anchors=collections.defaultdict(set);checked=0;literal_count=0;unknown=0
    by={}
    for b in receipts:
        f=parse(source[b["source"]]["raw"].encode());g=b["geometry"]
        if f is None:
            base.req(g is None,"unparsed source obtained explicit identity authority");unknown+=1;continue
        if b["mode"]=="stock":
            base.req(g is None,"stock identity changed");continue
        w=g["identity_width"];base.req(w==20,"fixed prospective identity width")
        orig=[base.unpack(t)for t in g["literal_typed_receipts"]];new=[base.unpack(t)for t in g["delivered_typed_receipts"]]
        base.req(len(orig)==len(new)==2,"both typed source receipts")
        by[(b["source"],b["mode"])]=g
        if b["mode"]=="literal":
            base.req(not g["explicit_source_authority"]and all(np.array_equal(x,y)for x,y in zip(orig,new)),"literal control changed identity")
            literal_count+=2;continue
        auth=g["explicit_source_authority"]
        base.req(len(auth)==2 and g["ephemeral_authority_closed"]is True,"ephemeral current claim contract")
        for p,a,x,y in zip(f.participants,auth,orig,new):
            tag=p.tag.resolve(f.raw).decode();literal=p.identity.resolve(f.raw).decode()
            payload=json.dumps(["HMCE.identity.v1","HMCE-UKC-native-identity",tag],sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
            digest=hashlib.sha256(payload).hexdigest()
            expected=np.asarray(code(seed,"hmce-opaque-anchor",[digest],w),dtype="<f4").astype(np.float64)
            base.req(a["status"]=="source_claim"and a["literal"]==literal and a["tag"]==tag and a["anchor_digest"]==digest and a["residual_equal"]is True,"exact actual raw tag claim")
            base.req(np.array_equal(y[:w],expected)and np.array_equal(x[w:],y[w:]),"actual stable identity block/residual bytes")
            h=base.sha(y[:w].astype("<f4").tobytes());tags[tag].add(h);aliases[tag].add(literal);literals[literal].add(tag);anchors[literal].add(h);checked+=1
    base.req(all(len(v)==1 for v in tags.values()) and len({next(iter(v))for v in tags.values()})==len(tags),"explicit tag stability/separation")
    # Role-swapped same-literal same-properties sources: source direction
    # collisions are measured before actual native raw q/tangent then reported
    # separately from native read/score/group collisions.
    pairs=[]
    for (sid,mode),g in by.items():
        p=sid.split("-")
        if len(p)!=6 or p[1]!="train" or p[3]!="0":continue
        op="-".join(p[:3]+["1"]+p[4:]);h=by.get((op,mode))
        if h is None:continue
        x,y=base.unpack(g["joint_direction"]),base.unpack(h["joint_direction"])
        pairs.append(dict(mode=mode,keys=[sid,op],exact=bool(np.array_equal(x,y)),cosine=float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y)))))
    groups={}
    for mode in ("literal","opaque","opaque_sham"):
        v=[x for x in pairs if x["mode"]==mode]
        groups[mode]=dict(n=len(v),exact=sum(x["exact"]for x in v),median_cos=float(np.median([x["cosine"]for x in v]))if v else None)
    result["identity_authority"]=dict(checked_actual_occurrences=checked,literal_control_occurrences=literal_count,unparsed_passthrough=unknown,
        distinct_tags=len(tags),tags_with_multiple_observed_aliases=sum(len(v)>1 for v in aliases.values()),
        homonym_literals=sum(len(v)>1 for v in literals.values()),tag_anchor_stable=True,
        joint_source_directions_role_swap=groups,
        explicit_tag_authority_not_autonomously_learned=True)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in d.items()if k in ("status","seed","rows","actual_geometry_native_joins","score_receipts","restored_arms","initial_causal_join","identity_authority")},indent=2))
if __name__=="__main__":main()
