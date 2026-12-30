"""Independent archived anchor and orthogonal completion audit."""
import argparse,base64,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
P=root.parent/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y33_independent_q8",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(v):return hashlib.sha256(v).hexdigest()
def decode(raw,shape):return np.frombuffer(base64.b64decode(raw,validate=True),dtype=np.float32).reshape(shape).copy()
def project(v,Q):
    # Independent sequential modified Gram-Schmidt implementation
    # instead of candidate's simultaneous matrix projection.
    x=v.copy()
    for _ in range(2):
        for u in Q:x-=float(x@u)*u
    return x
def candidate(key,k,j,version):
    if j>=8:return np.eye(24)[j-8]
    d=hashlib.sha256(json.dumps(key,separators=(",",":"),ensure_ascii=False).encode()+b"\0"+version.encode()+bytes((k,j))).digest()
    return np.array([(-1.)**(1-(d[i]&1))for i in range(24)])/np.sqrt(24.)
def audit(r,path):
    source={tuple(x["key"]):x for x in r["source_receipts"]};actual={};h=hashlib.sha256();count=0
    with path.open("rb")as f:
        for l in f:
            h.update(l);d=json.loads(l)
            if d["stage"]=="relation_cleanup"and d["source_proposal"]and d["event_leaf"]["training"]:
                e=d["event_leaf"];key=tuple(e["stable_key"]);a=decode(e["anchor"]["b64"],(64,));req(sha(a.tobytes())==e["anchor"]["sha256"],"actual archived anchor bytes")
                if key in actual:req(actual[key].tobytes()==a.tobytes(),"same actual source anchor")
                else:actual[key]=a
                count+=1
    native=json.load((root.parent/"y24"/"evidence"/(path.stem+".audit.json")).open());req(h.hexdigest()==r["raw_sha256"]==native["raw_sha256"]and count==r["actual_anchor_observations"] and set(actual)==set(source),"actual archived source SHA/inventory")
    frames=[];max_error=0.;q8_exact=0
    for key,d in sorted(source.items()):
        a=decode(d["anchor_f32_b64"],(64,));F=decode(d["frame_f32_b64"],(24,64))
        req(a.tobytes()==actual[key].tobytes()and sha(a.tobytes())==d["anchor_sha256"]and sha(F.tobytes())==d["frame_sha256"],"exact derived stored chart bytes")
        norm=float(np.linalg.norm(a.astype(np.float64)));old=np.stack([q.action(a,i)for i in range(8)])
        req(F[:8].tobytes()==old.tobytes(),"independent old Q8 bytes");q8_exact+=8
        Q=[v.astype(np.float64)[:24]/norm for v in old]
        for m in d["pivots"]:
            k=m["axis"];j=m["pivot"];v=project(candidate(list(key),k,j,r["version"]),Q);n=float(np.linalg.norm(v))
            req(abs(n-m["residual_norm"])<1e-12 and n>=.1,"independent pinned residual")
            v/=n;z=F[k,:24].astype(np.float64);err=float(np.max(np.abs(norm*v-z)));max_error=max(max_error,err)
            req(err<5e-8 and not np.any(F[k,24:]),"independent exact source chart up to FP32 roundoff")
            Q.append(v)
        frames.append(F.astype(np.float64)[:,:24])
    for n in (8,12,16,24):
        X=np.concatenate([f[:n]for f in frames]);X/=np.linalg.norm(X,axis=1,keepdims=True)
        G=X@X.T;i,j=np.triu_indices(len(X),1);v=G[i,j];same=i//n==j//n;g=r["geometry"][str(n)]["conditional_frame"]
        req(abs(np.mean(v*v)-g["mean_squared_gram"])<1e-12 and abs(np.abs(v[same]).max()-g["same_abs_max"])<1e-12,"independent codebook Gram metrics")
        req(abs(np.mean(v*v)-(len(X)-24)/(24*(len(X)-1)))<1e-12 if n==24 else True,"conditional complete frame achieves tight Welch bound")
    return dict(raw=path.name,actual_anchor_observations=count,anchors=len(actual),exact_Q8_axes=q8_exact,independent_extra_axis_checks=16*len(actual),max_extra_FP32_abs_error=max_error)
p=argparse.ArgumentParser();p.add_argument("raw",nargs=2,type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
r=json.load((root/"geometry.json").open());res=[audit(x,y)for x,y in zip(r,a.raw)]
out=dict(status="INDEPENDENT_Y33_FRAME_AUDIT_PASS",owners=res,execution_permitted=False)
with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
print(out)
