"""Detached Q8 algebra on archived actual native training source anchors."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import octonion_extension as o
import quaternion_leaf as q
def req(v,m):
    if not v:raise RuntimeError(m)
def anchor(t):
    b=base64.b64decode(t["b64"],validate=True)
    req(t["dtype"]=="float32"and t["shape"]==[64]and hashlib.sha256(b).hexdigest()==t["sha256"],"actual typed anchor bytes")
    return np.frombuffer(b,dtype=np.float32).copy(),t["sha256"]
def run(raws):
    count=0;sha_set=set();pair_err=0.;norm_err=0.;compat=0;changed=0;cos=[];ids=[]
    for p in raws:
        seen={};start=None;terminal=None
        with p.open()as f:
            for l in f:
                r=json.loads(l)
                if r["stage"]=="start":start=r
                if r["stage"]=="terminal":terminal=r
                if r["stage"]!="relation_cleanup"or not r["source_proposal"]:continue
                event=r["event_leaf"];req(event["training"],"training source anchors only")
                k=tuple(event["stable_key"]);a,h=anchor(event["anchor"])
                if k in seen:req(seen[k][1]==h,"stable exact source anchor")
                else:seen[k]=(a,h)
        req(start is not None and terminal is not None and terminal["status"]=="COMPLETE"and len(seen)==5,"completed actual Q4 owner")
        ids.append(dict(seed=start["seed"],credit_arm=start["credit_arm"]))
        for a,h in seen.values():
            count+=1;sha_set.add(h);z=np.stack([o.action(a,i)for i in range(8)]).astype(np.float64);G=z@z.T;radius=float(a.astype(np.float64)@a.astype(np.float64));pair_err=max(pair_err,float(np.abs(G[np.triu_indices(8,1)]).max()));norm_err=max(norm_err,float(np.abs(G.diagonal()-radius).max()))
            req(np.max(np.abs(G-np.eye(8)*radius))<2e-15,"actual anchor eight-axis algebra")
            for i in range(3):req(o.action(a,i).tobytes()==q.event_action(a,i).tobytes(),"Q4 retained axis exact");compat+=1
            old=q.event_action(a,3).astype(np.float64);new=o.action(a,3).astype(np.float64)
            changed+=int(old.tobytes()!=new.tobytes());cos.append(float(old@new/np.sqrt((old@old)*(new@new))))
    return dict(observed_owner_anchors=count,distinct_anchor_byte_hashes=len(sha_set),same_anchor_pairs=28*count,max_offdiag=pair_err,max_norm_square_error=norm_err,legacy_axis_0_1_2_exact=compat,legacy_axis_3_changed=changed,legacy_axis_3_cosine_range=[min(cos),max(cos)],legacy_axis_3_mean_cosine=float(np.mean(cos)),owner_inventory=ids,native_Q8_training=False,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=run(a.raw)
    with a.out.open("x")as f:json.dump(o,f,indent=2,sort_keys=True);f.write("\n")
    print(o)
if __name__=="__main__":main()
