"""Wave A7: nonlinear, overlapping variable-cardinality prototype stress."""
from __future__ import annotations
import argparse,hashlib,json,math,sys,time,resource
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"wave_a6"),str(root/"wave_a4"),str(root/"wave_a5")]
from experiment_a6 import (S,FACETS,OLD,KNOWN,RARE,UNKNOWN_VAL,UNKNOWN_TEST,KOLD,KNEW,KEEP,LocalStats,
    SensorBank,PrototypeModel,local_stats,combine,grow_sensor,MEMORY_BUDGET)
from experiment_a4 import (IMBALANCES,PHASES,RIDGE,EPS,build_stats,add_stats,reggram,Model,design,f1,evidence_edges,close,guard)
from experiment_a5 import (groups,calibration_groups)
SEEDS=(281,283,293)
MODES=("saturating","occluded")


def make_world(seed,mode,imbalance,phase):
    s=S;rng=np.random.default_rng(seed)
    d=np.zeros((s.leaves,s.p))
    for j in range(s.leaves):
        take=rng.choice(s.p,max(12,s.p//16),replace=False);d[j,take]=rng.uniform(.4,1.3,size=len(take))
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    mix=rng.normal(size=(s.leaves,s.p))/np.sqrt(s.p);latent=rng.normal(size=(s.leaves,24))
    inter=rng.normal(size=(24,s.p))/np.sqrt(24*s.p)
    memberships=np.stack([rng.choice(s.parents,2,replace=False)for _ in range(s.leaves)])
    pg=np.array([[j%s.grand,(j+1)%s.grand]for j in range(s.parents)])
    seen=set();splits={}
    order=("old_test","new_test","high_order","rare_test","unknown_test","unknown_val",
           "witness_a","witness_b","old_val","new_val","old_train","new_train")
    ntest=512
    def initial(rg):
        c=np.full((FACETS,2),-1,dtype=int)
        for f in range(FACETS):
            n=int(rg.choice((0,1,2),p=(.15,.55,.30)))
            if n:c[f,:n]=np.sort(rg.choice(OLD,n,replace=False))
        return c
    def set_value(c,f,value,rg,second=True):
        # Fixed variable cardinality, unknown can coexist with known.
        another=int(rg.integers(0,OLD))if second and rg.random()<.48 else -1
        c[f]=sorted((value,another)) if another>=0 else (value,-1)
    def candidate(rg,name):
        c=initial(rg)
        if name.startswith("old"):return c
        if name.startswith("unknown"):
            nu=int(rg.integers(1,3));idx=rg.choice(FACETS,nu,replace=False)
            choices=UNKNOWN_VAL if name=="unknown_val"else UNKNOWN_TEST
            for i in range(FACETS):
                if i not in idx and rg.random()<.35:set_value(c,i,int(rg.integers(OLD,KNOWN)),rg)
            for i in idx:set_value(c,i,int(rg.choice(choices)),rg)
            return c
        nn=int(rg.integers(4,FACETS+1))if name in ("high_order","rare_test")else int(rg.integers(1,4))
        if name.startswith("witness"):nn=int(rg.integers(0,FACETS+1))
        if nn:
            idx=rg.choice(FACETS,nn,replace=False)
            for i in idx:set_value(c,i,int(rg.integers(100,KNOWN)if name=="new_train"else rg.integers(OLD,KNOWN)),rg)
            if name=="rare_test":set_value(c,idx[0],int(rg.choice(RARE)),rg)
        return c
    for name in order:
        rg=np.random.default_rng(seed+1000+order.index(name)*43)
        n=ntest if "train"not in name else 2*s.leaves if name=="old_train"or imbalance=="balanced"else 8*s.leaves
        out=[]
        if name=="new_train":
            for facet in range(FACETS):
                for val in RARE:
                    count=0
                    while count<4:
                        arr=initial(rg);set_value(arr,facet,val,rg)
                        for j in range(FACETS):
                            if j!=facet and rg.random()<.18:set_value(arr,j,int(rg.integers(100,KNOWN)),rg)
                        q=tuple(map(int,arr.flatten()))
                        if q not in seen:out.append(q);seen.add(q);count+=1
        while len(out)<n:
            q=tuple(map(int,candidate(rg,name).flatten()))
            if q not in seen:out.append(q);seen.add(q)
        splits[name]=np.array(out,dtype=np.int64).reshape(-1,FACETS,2)
    shift_rng=np.random.default_rng(seed+9821)
    gain=np.exp(shift_rng.normal(0,.35,size=s.p));perm=shift_rng.permutation(s.p);offset=shift_rng.uniform(0,.03,size=s.p)
    def shift(x):return np.maximum(.78*x*gain+.22*x[:,perm]+offset,0.)
    def draw(name,c):
        rg=np.random.default_rng(seed+2000+order.index(name)*37)
        leaf=np.zeros((len(c),s.leaves),dtype=bool)
        par=np.zeros((len(c),s.parents),dtype=bool)
        x=np.zeros((len(c),s.p));z=np.zeros((len(c),24));z2=np.zeros_like(z)
        total=(c>=0).sum(axis=(1,2))
        for f in range(FACETS):
            # Conditional second-parent activation based on simultaneous
            # context of next facet, not globally true leaf containment.
            nxt=c[:,(f+1)%FACETS,:]
            conditional=(nxt>=0).sum(1)==2
            conditional|=((nxt[:,0]>=0)&(nxt[:,0]%3==0))
            for j in range(2):
                valid=c[:,f,j]>=0;row=np.flatnonzero(valid)
                ids=c[valid,f,j]+f*s.levels
                leaf[row,ids]=True
                par[row,memberships[ids,0]]=True
                sel=conditional[valid]
                par[row[sel],memberships[ids[sel],1]]=True
                strength_rng=np.random.default_rng(seed+5000+order.index(name)*137+f*2+j)
                x[row]+=(d if mode=="saturating"else mix)[ids]*strength_rng.uniform(.7,1.3,size=(len(row),1))
                l=latent[ids];z[row]+=l;z2[row]+=l*l
        # Nonlinear interaction available only through sensor vector.
        pair=.5*(z*z-z2)@inter
        if mode=="saturating":x=np.tanh(np.maximum(.8*x+.18*pair,0.))
        else:
            x=np.sqrt(np.maximum(x+.23*pair,0.))
            # Independent observation dropout, unknown to learner at inference.
            mask_rng=np.random.default_rng(seed+4000+order.index(name)*37)
            x*=mask_rng.random(x.shape)>.25
        noise_rng=np.random.default_rng(seed+3000+order.index(name)*37)
        x=np.maximum(x+noise_rng.normal(0,.035,size=x.shape),0.)
        grand=np.zeros((len(c),s.grand),dtype=bool)
        for j in range(s.parents):
            grand[:,pg[j,0]]|=par[:,j]
            grand[:,pg[j,1]]|=par[:,j]&(total>=9)
        y=np.concatenate((leaf,par,grand),axis=1)
        if phase=="nonstationary" and (name.startswith("new")or name in ("high_order","rare_test","unknown_test","unknown_val")):x=shift(x)
        return x,y,c
    rows={name:draw(name,c)for name,c in splits.items()}
    ox,oy,oc=rows["old_test"];rows["old_shift"]=(shift(ox),oy,oc)
    return rows

def fit_generalized(bank,st,affine_stats,old_y,new_y,*,conditional=True):
    a=bank.a;k=a.shape[1];center=st.total@a/st.n
    zz=a.T@st.xx@a/st.n-np.outer(center,center)
    idx=np.zeros((S.leaves,KEEP),dtype=np.int32);wout=np.zeros((S.leaves,KEEP));offset=np.zeros(S.leaves)
    for ids in groups()[:-1]:
        weights=st.count[ids];p=weights/st.n
        std=np.sqrt(np.maximum(p*(1-p),1/st.n))
        yy=np.zeros((len(ids),len(ids)))
        for labels in (old_y,new_y):
            for i in range(0,len(labels),256):
                t=labels[i:i+256][:,ids].astype(float);yy+=t.T@t
        yy=yy/st.n-np.outer(p,p)
        zy=(st.raw_sum[ids]@a).T/st.n-center[:,None]*p
        standardized=yy/std[:,None]/std[None,:]
        standardized.flat[::len(std)+1]+=.05
        scaled=zy/std[None,:]
        joint=np.linalg.solve(standardized,scaled.T)
        # Regression residual nuisance covariance; fixed standardized ridge.
        residual=zz-scaled@joint;residual=(residual+residual.T)*.5
        shrink=.10*float(np.trace(residual))/k+.005
        residual.flat[::k+1]+=shrink
        effect=(joint/std[:,None])if conditional else (zy.T/np.maximum(p*(1-p),1/st.n)[:,None])
        effect*= (weights/(weights+2))[:,None]
        raw=np.linalg.solve(residual,effect.T).T;raw[weights==0]=0.
        chosen=np.argsort(-np.abs(raw),axis=1,kind="stable")[:,:KEEP];v=np.take_along_axis(raw,chosen,axis=1)
        idx[ids]=chosen;wout[ids]=v;offset[ids]=-.5*(np.take_along_axis(effect,chosen,axis=1)*v).sum(1)
    aug=np.zeros((S.p+1,k+1));aug[:S.p,:k]=a;aug[-1,-1]=1.
    g=reggram(affine_stats);c=affine_stats[1][:,S.leaves:]
    coarse=np.linalg.solve(aug.T@g@aug,aug.T@c)
    model=PrototypeModel(bank,idx,wout,offset,center,st.count>0,st.count.copy(),coarse)
    if model.bytes>MEMORY_BUDGET:raise AssertionError("numeric inference budget")
    return model

def witness_inventory(a,b):
    # Explicit actual observation payload identity; not cryptographic source
    # authority, nor proof that two instruments are truly independent.
    seen_ids=set();seen_payload=set();sources=set()
    for source,ids,x in (a,b):
        if source in sources or len(ids)!=len(x)or len(set(map(int,ids)))!=len(ids):return False
        sources.add(source);ids=set(map(int,ids))
        if ids&seen_ids:return False
        seen_ids|=ids
        digests={hashlib.sha256(np.ascontiguousarray(q).tobytes()).digest()for q in x}
        if len(digests)!=len(x)or digests&seen_payload:return False
        seen_payload|=digests
    return True

def provenance_control():
    # Deliberately separate synthetic control, not natural witness authority.
    # True edge fails in each stream, then both label records are corrupted
    # before capture; distinct sensory bytes cannot prove labels genuine.
    rng=np.random.default_rng(99)
    xa=rng.random((8,8));xb=rng.random((8,8))
    ya=np.array([[1,i%2]for i in range(8)],dtype=bool);yb=ya.copy()
    vote=lambda y:bool(y[:,0].sum()>=4 and not (y[:,0]&~y[:,1]).any())
    genuine=vote(ya)and vote(yb)
    corrupt_a=ya.copy();corrupt_b=yb.copy();corrupt_a[:,1]=True;corrupt_b[:,1]=True
    accepted=witness_inventory(("a",range(8),xa),("b",range(8,16),xb))and vote(corrupt_a)and vote(corrupt_b)
    return {"genuine_false_edge_accepted":genuine,"both_coherent_corrupt_accepted":accepted,
            "renamed_copy_refused":not witness_inventory(("a",range(8),xa),("b",range(8,16),xa.copy()))}

def group_threshold(scores,y,seen):
    out=np.zeros(S.labels)
    for ids in calibration_groups():
        valid=ids if ids[0]>=S.leaves else ids[seen[ids]]
        if not len(valid):out[ids]=np.inf;continue
        flat=scores[:,valid].reshape(-1);ts=np.quantile(flat,[.5,.75,.85,.9,.93,.95,.97,.98,.99,.995,.999,.9999])
        if ids[0]<S.leaves:
            truth=y[:,valid];known=truth.any(1);unknown=y[:,ids[~seen[ids]]].any(1);unknown_only=unknown&~known
            def objective(t):
                p=scores[:,valid]>=t;f=f1(p,truth)["micro"]
                refusal=float((~p.any(1)&unknown_only).sum()/max(1,unknown_only.sum()))
                return ((.75*f+.25*refusal)if unknown_only.any()else f,f,t)
        else:
            def objective(t):return (f1(scores[:,valid]>=t,y[:,valid])["micro"],t)
        out[ids]=max(ts,key=objective)
    return out

def raw_rank(scores,y,seen,rare_ids):
    aps=[];rare_rr=[];rare_at2=[];novel_rr=[]
    for ids in groups()[:-1]:
        active=ids[seen[ids]];truth=y[:,active]
        order=np.argsort(-scores[:,active],axis=1,kind="stable")
        ranked=np.take_along_axis(truth,order,axis=1);counts=truth.sum(1);pos=counts>0
        prec=ranked.cumsum(1)/np.arange(1,len(active)+1)[None,:]
        ap=(prec*ranked).sum(1)/np.maximum(counts,1);aps.extend(ap[pos].tolist())
        # Reciprocal rank of actual true rare leaf; multiple positives allowed.
        inv=np.empty_like(order);np.put_along_axis(inv,order,np.broadcast_to(np.arange(len(active)),order.shape),axis=1)
        ri=np.isin(active,rare_ids)
        mask=truth[:,ri]
        if mask.any():
            ranks=inv[:,ri][mask]+1;rare_rr.extend((1./ranks).tolist());rare_at2.extend((ranks<=2).tolist())
    return {"known_facet_AP":float(np.mean(aps))if aps else None,"known_facet_rows":len(aps),
            "rare_positive_count":len(rare_rr),"rare_MRR":float(np.mean(rare_rr))if rare_rr else None,
            "rare_recall_at_2":float(np.mean(rare_at2))if rare_at2 else None}

def unknown_eval(pred,y,seen):
    unknown_only=0;unknown_refused=0;mixed=0;mixed_true=0;mixed_hit=0;mixed_false=0
    known_count=0;known_refused=0
    for ids in groups()[:-1]:
        unseen=ids[~seen[ids]];active=ids[seen[ids]]
        ut=y[:,unseen].any(1);kt=y[:,active].any(1)
        only=ut&~kt;both=ut&kt
        pp=pred[:,active];tt=y[:,active]
        unknown_only+=int(only.sum());unknown_refused+=int((only&~pp.any(1)).sum())
        mixed+=int(both.sum());mixed_true+=int(tt[both].sum());mixed_hit+=int((pp[both]&tt[both]).sum());mixed_false+=int((pp[both]&~tt[both]).sum())
        known_count+=int(kt.sum());known_refused+=int((kt&~pp.any(1)).sum())
    return {"unknown_only_facets":unknown_only,"unknown_only_refusal":unknown_refused/max(1,unknown_only),
            "mixed_facets":mixed,"mixed_known_recall":mixed_hit/max(1,mixed_true),
            "mixed_false_predictions_per_facet":mixed_false/max(1,mixed),
            "known_nonempty_facets":known_count,"known_nonempty_false_refusal":known_refused/max(1,known_count)}

def eval_model(name,model,rows,seen,edges,rare_ids):
    vx=np.concatenate((rows["old_val"][0],rows["new_val"][0],rows["unknown_val"][0]));vy=np.concatenate((rows["old_val"][1],rows["new_val"][1],rows["unknown_val"][1]))
    vs=model.predict(vx);t=group_threshold(vs,vy,seen);out={}
    for k in ("old_test","old_shift","new_test","high_order","rare_test","unknown_test"):
        x,y,_=rows[k];model.predict(x);elapsed=[]
        for _ in range(3):start=time.perf_counter();scores=model.predict(x);elapsed.append(time.perf_counter()-start)
        pred=scores>=t;pred[:,:S.leaves]&=seen[None,:]
        ranked=raw_rank(scores,y,seen,rare_ids);unknown=unknown_eval(pred,y,seen)
        routed_input=np.zeros_like(pred);routed_input[:,:S.leaves]=pred[:,:S.leaves]
        routed=close(routed_input,edges)
        out[k]={"rank":ranked,"unknown":unknown,"leaf":f1(pred[:,:S.leaves],y[:,:S.leaves]),
                "rare":f1(pred[:,rare_ids],y[:,rare_ids]),"direct_coarse":f1(pred[:,S.leaves:],y[:,S.leaves:]),
                "routed_coarse":f1(routed[:,S.leaves:],y[:,S.leaves:]),"full":f1(pred,y),
                "median_predict_ms":float(np.median(elapsed))*1e3,"rows":len(x)}
    return {"name":name,"payload_bytes":model.bytes,"thresholds":[float(t[i[0]])for i in calibration_groups()],"eval":out}

def run(seed,mode,imbalance,phase):
    rows=make_world(seed,mode,imbalance,phase);xt,yt,_=rows["old_train"];xa,ya,_=rows["new_train"]
    counts=yt.sum(0)+ya.sum(0);seen=counts[:S.leaves]>0
    rare=np.array([i for i in range(S.leaves)if i%S.levels in RARE])
    if not np.all(counts[rare]==4)or np.any(counts[:S.leaves][np.array([i%S.levels>=KNOWN for i in range(S.leaves)])]):
        raise AssertionError("fixed rare/unknown dose")
    tc=np.concatenate((yt[:,:S.leaves],ya[:,:S.leaves])).reshape(-1,FACETS,S.levels).sum(-1)
    if np.all(tc==1):raise AssertionError("exclusive A6 eligibility should fail in variable world")
    old_aff=build_stats((xt,yt));aff=add_stats(old_aff,build_stats((xa,ya)))
    t0=time.perf_counter();dense=Model(None,np.linalg.solve(reggram(aff),aff[1]));dms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();old=local_stats(xt,yt);new=local_stats(xa,ya);combined=combine(old,new);oldbank,bank=grow_sensor(old,new)
    generalized=fit_generalized(bank,combined,aff,yt,ya,conditional=True);gms=(time.perf_counter()-t0)*1e3
    t0=time.perf_counter();naive=fit_generalized(bank,combined,aff,yt,ya,conditional=False);nms=(time.perf_counter()-t0)*1e3
    wa,wb=rows["witness_a"],rows["witness_b"]
    intact=witness_inventory(("actual_a",range(len(wa[0])),wa[0]),("actual_b",range(len(wa[0]),len(wa[0])+len(wb[0])),wb[0]))
    duplicate=witness_inventory(("actual_a",range(len(wa[0])),wa[0]),("renamed_b",range(len(wa[0]),len(wa[0])*2),wa[0].copy()))
    if not intact or duplicate:raise AssertionError("actual witness receipt control")
    edges,er=evidence_edges(yt,ya,[wa[1],wb[1]])
    out=[]
    for name,m,ms in (("dense",dense,dms),("generalized",generalized,gms),("naive_contrast",naive,nms)):
        r=eval_model(name,m,rows,seen,edges,rare);r["fit_ms"]=ms;out.append(r);guard()
    xold=rows["old_test"][0]
    return {"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"cardinality_hist":np.bincount(tc.flatten(),minlength=3).tolist(),
            "old_exclusive_eligible":False,"rare_support_min":int(counts[rare].min()),"rare_support_max":int(counts[rare].max()),
            "seen_leaf_count":int(seen.sum()),"old_axis_prefix_exact":bool(np.array_equal(oldbank.encode(xold),bank.encode(xold)[:,:KOLD])),
            "old_axis_bytes_exact":bool(np.array_equal(oldbank.a,bank.a[:,:KOLD])),"old_ids_exact":oldbank.ids==bank.ids[:KOLD],
            "witness_actual_distinct":intact,"witness_renamed_copy_refused":not duplicate,"provenance_control":provenance_control(),
            "models":out,"hierarchy":er,"local_stats_bytes":old.bytes+new.bytes,
            "affine_stats_bytes":aff[0].nbytes+aff[1].nbytes,"peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();r=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    out=run(seed,mode,imbalance,phase);r.append(out);print(phase,imbalance,mode,seed,"done",out["peakRSS_KiB"],flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA7","rows":r,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
