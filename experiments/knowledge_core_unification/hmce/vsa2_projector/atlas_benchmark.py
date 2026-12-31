"""Explicit synthetic latent-space experiments; no language or physical qualification."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from time import perf_counter
import numpy as np
from .semantic_atlas import Catalog, Observation, Pair, Refused, Policy, D


class World:
    def __init__(self,seed,noise=0.):
        self.noise=noise
        self.noise_rng=np.random.default_rng(seed+70000)
        self.rng=np.random.default_rng(seed)
        self.theta=np.linalg.qr(self.rng.normal(size=(D,D)))[0]
        self.counter=0
        self.ctx="observed-scene"
        # Dense ambient clusters under one frozen input transform.
        self.centers=[np.eye(D)[i]*7.0@self.theta for i in range(5)]
        self.q0=np.linalg.qr(self.rng.normal(size=(D,D)))[0]
        self.q1=np.linalg.qr(self.rng.normal(size=(D,D)))[0]

    def x(self,k,n):
        return self.centers[k]+self.rng.normal(0,.15,(n,D))@self.theta

    def uid(self):
        self.counter+=1; return str(self.counter)

    def obs(self,points,origin="observed",ctx=None):
        out=[]
        for x in points:
            g=self.uid();out.append(Observation("group-"+g,"receipt-"+g,ctx or self.ctx,x,origin))
        return out

    def pairs(self,points,transform):
        out=[]
        for x in points:
            g=self.uid();out.append(Pair("pair-group-"+g,"pair-receipt-"+g,self.ctx,x,transform(x)+self.noise_rng.normal(0,self.noise,D)))
        return out

    def theta_sha(self):
        return sha256(self.theta.tobytes()).hexdigest()


def _err(result,target):
    if result["status"]!="inferred":
        return None
    return float(np.linalg.norm(np.asarray(result["point"])-target))


def _metric(errors, tol=.10):
    valid=[e for e in errors if e is not None]
    return {"n":len(errors),"inferred":len(valid),"correct":sum(e<=tol for e in valid),
            "wrong":sum(e>tol for e in valid),"mean_l2":float(np.mean(valid)) if valid else None,
            "max_l2":max(valid) if valid else None}


def _combine(a,b):
    return np.concatenate((a,b),axis=0)


def counterfactual(seed,noise=0.):
    w=World(seed,noise); c=Catalog("experiment-"+str(seed))
    theta0=w.theta_sha()
    both=lambda n:_combine(w.x(0,n),w.x(1,n))
    root=c.birth(w.ctx,w.obs(both(128)),w.obs(both(48)),w.obs(w.x(4,48)),anchors=(0,8))
    # Original relation applies identically to both neighborhoods.
    t0=lambda x:x@w.q0
    # New independent paired experience changes only region B.
    t1=lambda x:x@w.q1
    oldlink=c.learn_link(root,"transform",w.pairs(both(128),t0),w.pairs(both(48),t0))
    qa,qb=w.x(0,64),w.x(1,64)
    target_a=np.asarray([t0(x) for x in qa]); target_b=np.asarray([t1(x) for x in qb])
    original_snapshot=c.snapshot(); original_digest=c.digest()
    frozen=Catalog.restore(original_snapshot)
    before_a=[c.infer(x,w.ctx,("transform",)) for x in qa]
    before_b=[c.infer(x,w.ctx,("transform",)) for x in qb]
    addresses=[]; address_refused=0
    for i,o in enumerate(w.obs(_combine(qa,qb))):
        try: addresses.append((i,c.pin(root,o)))
        except Refused: address_refused+=1
    originals=[c.resolve(a) for _,a in addresses]
    old_historical=[c.infer_pinned(a,"transform") for _,a in addresses]
    live=c; c=c.fork()  # stage all acquisition off-line; previous M remains unchanged
    # Geometric split is learned from new, unlabelled observations.
    children,diag=c.split(root,w.obs(both(192)),w.obs(both(64)),w.obs(w.x(4,48)))
    # Independent paired calibration assigns child via SOURCE cue geometry,
    # never via future query target or held target ID.
    child_a=c.route(w.centers[0],w.ctx).candidates[0].chart
    child_b=c.route(w.centers[1],w.ctx).candidates[0].chart
    assert {child_a,child_b}==set(children)
    restored_a=c.carry_link(oldlink,child_a,w.pairs(w.x(0,64),t0))
    new_b=c.learn_link(child_b,"transform",w.pairs(w.x(1,256),t1),w.pairs(w.x(1,64),t1))
    live.publish(c,expected_digest=original_digest); c=live
    after_a=[c.infer(x,w.ctx,("transform",)) for x in qa]
    after_b=[c.infer(x,w.ctx,("transform",)) for x in qb]
    frozen_b=[frozen.infer(x,w.ctx,("transform",)) for x in qb]
    preserved=sum(a["point"]==b["point"] and a["status"]==b["status"] for a,b in zip(before_a,after_a))
    immutable=sum(before==c.resolve(a) for before,(_,a) in zip(originals,addresses))
    transferred=[]; refused_transfer=0
    for i,ad in addresses:
        try:
            v=c.transport(ad,child_a if i<len(qa) else child_b)
            transferred.append(v.reconstruction_error)
        except Refused: refused_transfer+=1
    # New category birth after two children; old pinned addresses must survive.
    third=c.birth(w.ctx,w.obs(w.x(2,128)),w.obs(w.x(2,48)),w.obs(both(48)),anchors=())
    # Metric adaptation changes current revision, leaves archived chart and links intact.
    old_third=w.obs(w.x(2,12)); saved=[]; refinement_pin_refused=0
    for o in old_third:
        try: saved.append(c.pin(third,o))
        except Refused: refinement_pin_refused+=1
    saved_values=[c.resolve(a) for a in saved]
    new_third=c.refine(third,w.obs(w.x(2,128)),w.obs(w.x(2,48)),w.obs(both(48)))
    refined_unchanged=sum(v==c.resolve(a) for v,a in zip(saved_values,saved))
    # Reject sham/inferred update atomically.
    digest_before_sham=c.digest(); sham_refused=False
    try:
        c.refine(new_third,w.obs(w.x(2,128),origin="inferred"),w.obs(w.x(2,48)),w.obs(both(48)))
    except Refused: sham_refused=True
    snapshot=c.snapshot(); restored=Catalog.restore(snapshot)
    historical_equal=sum(c.infer_pinned(a,"transform")==v for (_,a),v in zip(addresses,old_historical))
    later_equal=sum(c.infer(x,w.ctx,("transform",))==v for x,v in zip(_combine(qa,qb),after_a+after_b))
    midpoint_routed=sum(c.route(x,w.ctx).status=="routed" for x in (qa+qb)/2)
    start=perf_counter()
    for x in _combine(qa,qb): c.route(x,w.ctx)
    route_us=(perf_counter()-start)*1e6/(len(qa)+len(qb))
    # OOD and context controls use identical cue in wrong context.
    wrong_context=sum(c.infer(x,"wrong-scene",("transform",))["status"]=="inferred" for x in qa)
    ood=sum(c.route(x,w.ctx).status!="unknown" for x in w.x(4,64))
    return {"seed":seed,"scope":"synthetic fixed observation transform; independent declared groups",
        "pair_training_noise_std":noise,"theta_unchanged":w.theta_sha()==theta0,"theta_sha256":theta0,
        "catalog_before":original_digest,"catalog_after":c.digest(),
        "state_changed":original_digest!=c.digest(),
        "root":root.space,"children":[r.space for r in children],"born_space":third.space,
        "birth_revision":[third.version,new_third.version],
        "split":diag,"before_A":_metric([_err(r,y) for r,y in zip(before_a,target_a)]),
        "before_B":_metric([_err(r,y) for r,y in zip(before_b,target_b)]),
        "after_A":_metric([_err(r,y) for r,y in zip(after_a,target_a)]),
        "after_B":_metric([_err(r,y) for r,y in zip(after_b,target_b)]),
        "frozen_M_B":_metric([_err(r,y) for r,y in zip(frozen_b,target_b)]),
        "protected_output_bitwise_equal":preserved,"protected_n":len(qa),
        "old_address_resolve_bitwise_equal":immutable,"old_address_n":len(addresses),"old_address_pin_refused":address_refused,"old_address_attempted":len(qa)+len(qb),
        "historical_link_read_equal":historical_equal,
        "post_birth_refine_read_equal":later_equal, "midpoint_routed":midpoint_routed,"midpoint_n":len(qa),
        "route_us_per_query":route_us,
        "transport_count":len(transferred),"transport_refused":refused_transfer,
        "transport_max_l2":max(transferred) if transferred else None,
        "refinement_old_address_equal":refined_unchanged,"refinement_n":len(saved),"refinement_pin_refused":refinement_pin_refused,
        "sham_refused":sham_refused,"sham_digest_unchanged":digest_before_sham==c.digest(),
        "wrong_context_inferred":wrong_context,"wrong_context_n":len(qa),
        "ood_routed":ood,"ood_n":64,"snapshot_roundtrip":restored.snapshot()==snapshot,
        "snapshot_bytes":len(snapshot.encode()),"query_wire_bytes":len(json.dumps(c.wire(c.route(qa[0],w.ctx))).encode()),
        "carried_link_unchanged":c.link(restored_a).rotation==c.link(oldlink).rotation,
        "changed_link":new_b,"active_spaces":len(c.active())}


def composition(seed,noise=0.):
    w=World(seed+10000,noise); c=Catalog("compose-"+str(seed))
    # Three distinct distributed neighborhoods; only component pairs are fit.
    refs=[]
    for k in range(3):
        others=[j for j in range(4) if j!=k]
        refs.append(c.birth(w.ctx,w.obs(w.x(k,160)),w.obs(w.x(k,64)),
                             w.obs(np.concatenate([w.x(j,32) for j in others]))))
    a,b,d=refs
    t0=lambda x:(x-w.centers[0])@w.q0+w.centers[1]
    t1=lambda x:(x-w.centers[1])@w.q1+w.centers[2]
    fit0=w.pairs(w.x(0,256),t0); fit1=w.pairs(w.x(1,256),t1)
    c.learn_link(a,"first",fit0,w.pairs(w.x(0,64),t0))
    c.learn_link(b,"second",fit1,w.pairs(w.x(1,64),t1))
    held=w.x(0,128)
    expected=[t1(t0(x)) for x in held]
    got=[c.infer(x,w.ctx,("first","second")) for x in held]
    single=[c.infer(x,w.ctx,("first",)) for x in held]
    # Same exact component pairs, different operator families. Baselines below
    # are uncalibrated raw outputs, not admitted predictions.
    def arrays(pairs):return np.array([p.before for p in pairs]),np.array([p.after for p in pairs])
    x0,y0=arrays(fit0); x1,y1=arrays(fit1)
    def affine(x,y):
        m=np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0]
        return lambda q: np.r_[q,1.]@m
    lin0,lin1=affine(x0,y0),affine(x1,y1)
    def nn(q,x,y):return y[np.argmin(np.sum((x-q)**2,axis=1))]
    lin=[float(np.linalg.norm(lin1(lin0(x))-y)) for x,y in zip(held,expected)]
    lookup=[float(np.linalg.norm(nn(nn(x,x0,y0),x1,y1)-y)) for x,y in zip(held,expected)]
    # Equal input, centroid-only endpoint baseline ignores individual content.
    centroid=[float(np.linalg.norm(w.centers[2]-y)) for y in expected]
    shuffled=w.pairs(w.x(0,256),t0)
    perm=w.rng.permutation(len(shuffled))
    from dataclasses import replace
    shuffled=[replace(p,after=shuffled[i].after) for p,i in zip(shuffled,perm)]
    digest=c.digest(); refused=False
    try:
        c.learn_link(a,"shuffle",shuffled,w.pairs(w.x(0,64),t0))
    except Refused: refused=True
    reversed_count=sum(c.infer(x,w.ctx,("second","first"))["status"]=="inferred" for x in held)
    # endpoint chart ID is not in infer input; check recovered neighborhood externally.
    endpoint_correct=sum(r["status"]=="inferred" and c.route(r["point"],w.ctx).status=="routed" and
                         c.route(r["point"],w.ctx).candidates[0].chart==d for r in got)
    return {"seed":seed,"held_composed":_metric([_err(r,y) for r,y in zip(got,expected)]),
        "held_single_step_control":_metric([_err(r,y) for r,y in zip(single,expected)]),
        "centroid_endpoint_control":_metric(centroid),
        "identity_control":_metric([float(np.linalg.norm(x-y)) for x,y in zip(held,expected)]),
        "same_pairs_flat_affine_control_uncalibrated":_metric(lin),
        "same_pairs_1nn_control_uncalibrated":_metric(lookup),
        "learned_two_link_float64_bytes":2*(D*D+2*D)*8,
        "affine_two_link_float64_bytes":2*(D+1)*D*8,
        "lookup_pair_float64_bytes":sum(x.nbytes for x in (x0,y0,x1,y1)),
        "reverse_order_inferred":reversed_count,"correct_endpoint_chart":endpoint_correct,"endpoint_n":len(held),
        "shuffle_fit_refused":refused,"shuffle_digest_unchanged":c.digest()==digest,
        "snapshot_bytes":len(c.snapshot().encode())}



def capacity(seed=2040,n=70):
    """More charts than input dimensions; synthetic isolation, not cognitive capacity."""
    w=World(seed)
    policy=Policy(min_fit=24,min_cal=12,min_negative=12,radius_factors=(2.,3.,4.))
    c=Catalog("capacity-"+str(seed),policy)
    rng=np.random.default_rng(seed+40)
    centers=rng.normal(size=(n,D)); centers=centers/np.linalg.norm(centers,axis=1,keepdims=True)*30
    point=lambda k,num: centers[k]+rng.normal(0,.025,(num,D))
    refs=[]
    for k in range(n):
        negative=point((k+1)%n,16)
        refs.append(c.birth(w.ctx,w.obs(point(k,32)),w.obs(point(k,16)),w.obs(negative)))
    q=[point(k,1)[0] for k in range(n)]
    start=perf_counter(); routes=[c.route(x,w.ctx,budget=1) for x in q]; elapsed=perf_counter()-start
    return {"seed":seed,"input_width":D,"active_spaces":len(c.active()),"highest_space_id":max(r.space for r in refs),
        "correct":sum(r.status=="routed" and r.candidates[0].chart==ref for r,ref in zip(routes,refs)),
        "n":n,"routed":sum(r.status=="routed" for r in routes),
        "wrong_routed":sum(r.status=="routed" and r.candidates[0].chart!=ref for r,ref in zip(routes,refs)),
        "unknown":sum(r.status=="unknown" for r in routes),
        "budget_exhausted":sum(r.status=="compute_budget_exhausted" for r in routes),
        "total_exact_evaluations":sum(r.exact_evaluated for r in routes),
        "total_coarse_rejected":sum(r.coarse_rejected for r in routes),
        "max_exact_per_query":max(r.exact_evaluated for r in routes),
        "route_us_per_query":elapsed*1e6/n,
        "catalog_json_bytes":len(c.snapshot().encode()),
        "query_wire_json_bytes":len(json.dumps(c.wire(routes[0])).encode())}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",type=int,nargs="+",default=[2027,2028,2029])
    p.add_argument("--out",required=True)
    p.add_argument("--noise",type=float,default=.008)
    args=p.parse_args()
    result={"scope":"synthetic geometry and state M intervention; not native/corpus performance","seeds":{}}
    for seed in args.seeds:
        row={}
        for name,run in (("counterfactual",counterfactual),("composition",composition)):
            try:
                row[name]=run(seed,args.noise)
            except Refused as e:
                row[name]={"seed":seed,"status":"refused","reason":str(e)}
        result["seeds"][str(seed)]=row
        print(seed, {k: (v.get("before_B"),v.get("after_B"),v.get("held_composed"),v.get("reason")) for k,v in row.items()},flush=True)
    try:
        result["capacity"]=capacity()
    except Refused as e:
        result["capacity"]={"status":"refused","reason":str(e)}
    print("capacity",result["capacity"],flush=True)
    with open(args.out,"w",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
