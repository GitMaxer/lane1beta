"""RFC13 scalability: fixed anonymous role assignments, 16/32 roles and
128/256 coordinates. Unlike the 8-role audit, role discovery is NOT tested
here. Sparse future law hidden from learner, unknown composition held out.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from semantic_atlas import AnchorStore,RoleBinding,PairSchema,observation,fit_atlas,fit_fixed,ReversibleAtlasIndex

CONFIGS=((1249,16,128),(1259,32,256),(1277,32,128))
WEIGHTS=np.array([[.9,.2,0],[.7,0,-.8],[0,1.1,.4],[-.7,0,.4],[0,-.6,.9],[.25,.4,.7]])


def run(seed,roles,dim):
    rng=np.random.default_rng(seed);schema=PairSchema(tuple(f"slot:{i:02}" for i in range(roles)),.005)
    truth=tuple(int(i) for i in rng.choice(schema.count,6,replace=False));pair=np.asarray([schema.pairs[i] for i in truth])
    def partition(name,worlds,holdout):
        result=[];stores=[]
        for i in range(worlds):
            world=f"{seed}:{name}:{i}";vectors=rng.normal(size=(max(80,2*roles),dim))
            vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
            ids=tuple(f"{world}:{j}" for j in range(len(vectors)))
            store=AnchorStore(world,dict(zip(ids,vectors)));bindings=[]
            for j in range(20):
                for _ in range(400):
                    ix=rng.choice(len(ids),roles,replace=False);v=vectors[ix]
                    g=np.einsum("ij,ij->i",v[pair[:,0]],v[pair[:,1]])*np.sqrt(dim)
                    if bool(g[0]>0 and g[1]>0)==holdout:break
                else:raise RuntimeError("composition sampling")
                b=RoleBinding(f"{world}:e{j}",world,schema.roles,tuple(ids[k] for k in ix))
                y=g@WEIGHTS+rng.normal(0,.025,3);result.append(observation(schema,store,b,y));bindings.append(b)
            stores.append((store,bindings))
        return result,stores
    tr,_=partition("fit",36,False);va,_=partition("select",16,False);ca,_=partition("cal",16,False)
    te,stores=partition("test",16,True)
    t0=time.perf_counter_ns();fit=fit_atlas(schema,f"synthetic-scale:{seed}",tr,va,ca,max_facets=12,retained_gain=.96)
    fit_ns=time.perf_counter_ns()-t0;atlas=fit.model;dense=fit.full
    fixed=fit_fixed(schema,atlas.role_snapshot,tr,tuple(range(len(atlas.facets))))
    def measure(m):
        vals=[];times=[]
        for repeat in range(3):
            start=time.perf_counter_ns();errors=[]
            for s,bs in stores:
                for b in bs:
                    pred=m.predict(s,b);errors.append(pred)
            times.append(time.perf_counter_ns()-start)
            vals=np.asarray(errors)
        return dict(mse=float(np.mean((vals-np.asarray([r.future for r in te]))**2)),median_prediction_ns=int(np.median(times)),
                    pair_products=len(te)*len(m.facets),coordinates=len(te)*len(m.facets)*dim)
    result={name:measure(m) for name,m in (("atlas",atlas),("dense",dense),("fixed",fixed))}
    exact=records=compact=dense_bytes=queries=dots=0
    for s,bs in stores:
        idx=ReversibleAtlasIndex(atlas,s)
        for b in bs:idx.add(b)
        full={b.event:schema.encode(s,b) for b in bs}
        for b in bs:
            q=idx.exact(b);expected=tuple(sorted(k for k,v in full.items() if v==full[b.event]))
            assert q.complete and q.matches==expected
            exact+=1;dots+=q.dot_products;queries+=1
        records+=len(bs);compact+=idx.coordinate_payload_bytes;dense_bytes+=idx.dense_coordinate_payload_bytes
    return dict(seed=seed,roles=roles,dim=dim,pairs=schema.count,selected=len(atlas.facets),promoted=atlas.promoted,
                recovered_true_pairs=len(set(atlas.facets)&set(truth)),truth_count=len(truth),fit_ns=fit_ns,
                train_events=len(tr),test_events=len(te),composition_heldout=True,scores=result,exact_queries=exact,
                index_records=records,compact_coordinate_bytes=compact,dense_coordinate_bytes=dense_bytes,index_query_dots=dots)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    trials=[run(*c) for c in CONFIGS]
    assert all(t["exact_queries"]==t["test_events"] for t in trials)
    Path(a.out).write_text(json.dumps(dict(schema="rfc13-scale-v1",trials=trials),indent=2,allow_nan=False))
    print(json.dumps(trials,indent=2))
