"""Wave A2: stable local membership suffix, independent evidence confirmation."""
from __future__ import annotations
from dataclasses import dataclass
import argparse,itertools,json,math,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import (P,FACETS,LEVELS,OLD_LEVELS,LEAVES,PARENTS,GRAND,LABELS,EPS,RIDGE,
    AxisBank,Stats,learn_dictionary,normalized_dict,sparse_code,unit_rows,design,
    threshold,learned_edges,close_membership,f1,metrics,fit_linear,eval_model)

SEEDS=(137,149,173)
MODES=("additive","entangled")
WORLDS=("balanced","confounded")
GROWTH=(4,6,8,12)
REDUCTION=.22
K0=20
OLD_SUPPORT=6
NEW_SUPPORT=4
MIN_WITNESS=4


def make_world(seed,mode,world):
    rng=np.random.default_rng(seed)
    d=np.zeros((LEAVES,P))
    for j in range(LEAVES):
        take=rng.choice(P,size=18,replace=False);d[j,take]=rng.uniform(.4,1.3,size=len(take))
    d=unit_rows(d);mix=rng.normal(size=(LEAVES,P))/np.sqrt(P)
    pair=rng.normal(size=(LEAVES,LEAVES,P))/np.sqrt(P)
    memberships=np.zeros((LEAVES,PARENTS))
    for j in range(LEAVES):memberships[j,rng.choice(PARENTS,size=2,replace=False)]=1
    pg=np.zeros((PARENTS,GRAND))
    for j in range(PARENTS):pg[j,[j%GRAND,(j+1)%GRAND]]=1
    all_comb=np.array(list(itertools.product(range(LEVELS),repeat=FACETS)),dtype=np.int64)
    options=list(map(tuple,all_comb[rng.permutation(len(all_comb))]))
    split={};used=set()
    def take(name,n,pred):
        selected=[c for c in options if c not in used and pred(c)][:n]
        if len(selected)!=n:raise RuntimeError("fixed split cannot be constructed")
        used.update(selected);split[name]=np.array(selected,dtype=np.int64)
    old=lambda c:max(c)<OLD_LEVELS
    hard=lambda c:sum(v>=OLD_LEVELS for v in c)>=3
    new=lambda c:not old(c) and not hard(c)
    allowed=lambda c:world=="balanced" or c[0]!=0 or c[1]==0
    take("old_train",112,lambda c:old(c) and allowed(c))
    take("old_val",32,lambda c:old(c) and allowed(c))
    take("new_train",300,lambda c:new(c) and allowed(c))
    take("new_val",64,lambda c:new(c) and allowed(c))
    take("old_test",48,old)
    take("new_test",100,new)
    take("high_order",80,hard)
    # Prospectively fixed disjoint witness intervention cohorts; additional
    # condition deliberately breaks confounded cooccurrence using fixture design.
    for name in ("witness_a","witness_b"):
        if world=="confounded":
            take(name+"_intervention",12,lambda c:c[0]==0 and c[1]!=0)
            take(name+"_other",58,lambda c:True)
            split[name]=np.concatenate((split.pop(name+"_intervention"),split.pop(name+"_other")))
        else:take(name,70,lambda c:True)
    def labels(c):
        ids=c+np.arange(FACETS)*LEVELS
        one=np.zeros((len(c),LEAVES));np.put_along_axis(one,ids,1.,axis=1)
        par=(one@memberships>0).astype(float);grand=(par@pg>0).astype(float)
        return np.concatenate((one,par,grand),axis=1),ids
    def draw(c,rep,start_id):
        c=np.repeat(c,rep,axis=0);y,ids=labels(c)
        if mode=="additive":
            strengths=rng.uniform(.8,1.2,size=(len(c),FACETS))
            x=(d[ids]*strengths[:,:,None]).sum(1)+rng.normal(0,.035,size=(len(c),P))
        else:
            x=mix[ids].sum(1)
            for i,j in itertools.combinations(range(FACETS),2):x+=.65*pair[ids[:,i],ids[:,j]]
            x=np.maximum(x+.12+rng.normal(0,.035,size=(len(c),P)),0.)
        # Observation IDs are simply opaque serial integers; no hidden role
        # or combination identity enters the learner or inference.
        return np.maximum(x,0.).astype(np.float64),y,c,np.arange(start_id,start_id+len(c))
    rows={};sid=0
    for name,c in split.items():
        rows[name]=draw(c,2 if "train" in name else 1,sid);sid+=len(rows[name][0])
    oracle,_=labels(all_comb)
    return rows,oracle


def confirmed_edges(train_y,witness_groups,min_support=MIN_WITNESS):
    if len(witness_groups)!=2 or type(min_support)is not int or min_support<1:
        raise ValueError("two explicit evidence cohorts")
    seen=set()
    for ids,y in witness_groups:
        if len(ids)!=len(y) or len(set(map(int,ids)))!=len(ids) or set(map(int,ids))&seen:
            raise ValueError("duplicate or misaligned event IDs")
        if y.ndim!=2 or y.shape[1]!=train_y.shape[1] or not np.isfinite(y).all() or not ((y==0)|(y==1)).all():
            raise ValueError("invalid observed label rows")
        seen.update(map(int,ids))
    cand=learned_edges(train_y);accepted=[];receipt=[]
    for c,p in cand:
        stats=[]
        for ids,y in witness_groups:
            supported=y[:,c]==1
            stats.append({"child_events":int(supported.sum()),"violations":int((supported&(y[:,p]==0)).sum())})
        ok=all(s["child_events"]>=min_support and s["violations"]==0 for s in stats)
        if ok:accepted.append((c,p))
        receipt.append({"edge":[c,p],"witness":stats,"accepted":ok})
    return tuple(accepted),receipt


@dataclass(frozen=True)
class SparseHead:
    indices:np.ndarray
    weights:np.ndarray
    bias:np.ndarray
    width:int

    @property
    def bytes(self):return self.indices.nbytes+self.weights.nbytes+self.bias.nbytes
    def predict(self,z):
        if z.ndim!=2 or z.shape[1]!=self.width:raise ValueError("coordinate width")
        # No dense materialization of head. Batch gather has bounded temporary.
        return (z[:,self.indices]*self.weights[None,:,:]).sum(axis=2)+self.bias
    def freeze(self):
        for x in (self.indices,self.weights,self.bias):x.flags.writeable=False
        return self


def sparse_head_from_stats(stats,*,width,support,bias):
    if not 1<=support<=width:raise ValueError("support")
    gram=stats.gram.copy()
    if bias:
        reg=np.eye(width+1)*RIDGE;reg[-1,-1]=.001
    else:reg=np.eye(width)*RIDGE
    gram+=reg
    coeff=np.linalg.solve(gram,stats.cross)
    idx=np.argsort(-np.abs(coeff[:width].T),axis=1,kind="stable")[:,:support].astype(np.int32)
    weights=np.zeros(idx.shape,dtype=np.float64);offset=np.zeros(len(idx))
    for j,inds in enumerate(idx):
        subset=np.r_[inds,width] if bias else inds
        solved=np.linalg.solve(gram[np.ix_(subset,subset)],stats.cross[subset,j])
        weights[j]=solved[:support]
        if bias:offset[j]=solved[-1]
    return SparseHead(idx,weights,offset,width).freeze()


def fit_sparse(z,y,support,bias):
    x=design(z) if bias else z
    return sparse_head_from_stats(Stats.from_rows(x,y),width=z.shape[1],support=support,bias=bias)


def adaptive_append(bank,train,val,old_val,seed):
    _,rtrain=bank.encode(train);_,rval=bank.encode(val);_,rold=bank.encode(old_val)
    cutoff=float(np.quantile(np.linalg.norm(rold,axis=1),.98))
    tr=np.linalg.norm(rtrain,axis=1)>cutoff
    va=np.linalg.norm(rval,axis=1)>cutoff
    base=float(np.linalg.norm(rval,axis=1).mean())
    choices=[];selected=None
    for k in GROWTH:
        if tr.sum()<2*k or not va.any():choices.append({"k":k,"status":"insufficient_novel_support"});continue
        d=learn_dictionary(rtrain[tr],k,seed+k)
        bank2=AxisBank(bank.dictionaries+(d,),bank.cutoffs+(cutoff,))
        _,rv=bank2.encode(val)
        reduction=(base-float(np.linalg.norm(rv,axis=1).mean()))/max(base,EPS)
        choices.append({"k":k,"reduction":reduction})
        if selected is None and reduction>=REDUCTION:selected=bank2
    return selected,{"cutoff":cutoff,"train_active":int(tr.sum()),"val_active":int(va.sum()),"choices":choices,
                     "selected":0 if selected is None else len(selected.dictionaries[-1])}


class LocalModel:
    def __init__(self,bank,old_head,suffix_head=None):
        self.bank=bank;self.old=old_head;self.suffix=suffix_head
        self.bytes=sum(d.nbytes for d in bank.dictionaries)+old_head.bytes+(0 if suffix_head is None else suffix_head.bytes)
    def predict(self,x):
        z,_=self.bank.encode(x);scores=self.old.predict(z[:,:self.old.width])
        if self.suffix is not None:scores=scores+self.suffix.predict(z[:,self.old.width:])
        return scores


def fit_local(bank,old_head,new_x,new_y):
    z,_=bank.encode(new_x);old=old_head.predict(z[:,:old_head.width]);suffix=z[:,old_head.width:]
    if not suffix.shape[1]:return LocalModel(bank,old_head),None,None
    residual=new_y-old;stats=Stats.from_rows(suffix,residual)
    h=sparse_head_from_stats(stats,width=suffix.shape[1],support=min(NEW_SUPPORT,suffix.shape[1]),bias=False)
    return LocalModel(bank,old_head,h),stats,(suffix,residual)


class Dense:
    def __init__(self,stats):
        self.coef=stats.solve();self.bytes=self.coef.nbytes
    def predict(self,x):return design(x)@self.coef


def fit_replay(bank,x,y):
    return fit_linear(x,y,lambda v:bank.encode(v)[0],sum(d.nbytes for d in bank.dictionaries))


def eval_one(name,model,splits,edges,t):
    out={}
    for k,(x,y,*_) in splits.items():
        t0=time.perf_counter();z=model.predict(x);elapsed=time.perf_counter()-t0
        out[k]=metrics(z,y,t,edges)|{"predict_ms":elapsed*1e3,"rows":len(x)}
    return {"name":name,"threshold":t,"model_bytes_lower_bound":model.bytes,"eval":out}


def run(seed,mode,world):
    ds,oracle=make_world(seed,mode,world)
    xt,yt,*_=ds["old_train"];xv,yv,*_=ds["old_val"]
    xa,ya,*_=ds["new_train"];xav,yav,*_=ds["new_val"]
    xall=np.concatenate((xt,xa));yall=np.concatenate((yt,ya))
    va=np.concatenate((xv,xav));vy=np.concatenate((yv,yav))
    raw_edges=learned_edges(yall)
    edge_confirm,receipt=confirmed_edges(yall,[(ds[k][3],ds[k][1])for k in ("witness_a","witness_b")])
    false=lambda e:[list(q) for q in e if np.any((oracle[:,q[0]]==1)&(oracle[:,q[1]]==0))]
    start=time.perf_counter()
    bank=AxisBank((learn_dictionary(xt,K0,seed+100),),(0.,))
    oldz,_=bank.encode(xt);old_head=fit_sparse(oldz,yt,OLD_SUPPORT,True)
    frozen=LocalModel(bank,old_head)
    t_old=threshold(frozen.predict(xv),yv)
    newbank,growth=adaptive_append(bank,xa,xav,xv,seed+200)
    if newbank is None:newbank=bank
    local,stats,local_rows=fit_local(newbank,old_head,xa,ya)
    growth["build_ms"]=(time.perf_counter()-start)*1e3
    xold=ds["old_test"][0];before,_=bank.encode(xold);after,_=newbank.encode(xold)
    suffix=after[:,K0:]
    none=(suffix==0).all(1)
    old_s=frozen.predict(xold);new_s=local.predict(xold)
    growth.update(old_ids_exact=newbank.axis_ids[:K0]==bank.axis_ids,old_dictionary_exact=np.array_equal(bank.dictionaries[0],newbank.dictionaries[0]),
        old_coordinate_exact=bool(np.array_equal(before,after[:,:K0])),old_head_same_object=local.old is old_head,
        old_no_suffix_rows=int(none.sum()),old_no_suffix_score_exact=bool(np.array_equal(old_s[none],new_s[none])),
        old_all_score_max_change=float(np.max(np.abs(old_s-new_s))))
    # Fixed twelve-axis full replay baseline (A1-like) and matched random local.
    fixed,_=bank.append(xa,xv,12,seed+300)
    replay=fit_replay(fixed,xall,yall)
    replay_t=threshold(replay.predict(va),vy)
    if newbank is not bank:
        d=normalized_dict(np.random.default_rng(seed+400).random((len(newbank.dictionaries[-1]),P)))
        random_bank=AxisBank(bank.dictionaries+(d,),newbank.cutoffs)
    else:random_bank=bank
    random_local,_,_=fit_local(random_bank,old_head,xa,ya)
    oldstats=Stats.from_rows(design(xt),yt);newstats=Stats.from_rows(design(xa),ya)
    dense_stats=Stats(oldstats.gram+newstats.gram,oldstats.cross+newstats.cross)
    dense=Dense(dense_stats);dense_t=threshold(dense.predict(va),vy)
    dense_oracle=Stats.from_rows(design(xall),yall)
    splits={k:ds[k]for k in ("old_test","new_test","high_order")}
    results=[eval_one(n,m,splits,edge_confirm,t)for n,m,t in (
        ("frozen",frozen,t_old),("local_sparse",local,t_old),("random_suffix",random_local,t_old),
        ("fixed12_full_replay",replay,replay_t),("dense_incremental",dense,dense_t))]
    # All models same confirmed graph; report local raw-train graph difference
    # separately without selecting model or threshold.
    x,y,*_=ds["high_order"];ps=local.predict(x)
    revision={"status":"no_suffix"}
    if stats is not None:
        z,r=local_rows;row=7;label=int(np.flatnonzero(ya[row,:LEAVES])[0]);corr=r.copy();corr[row,label]-=1
        revised=stats.revise(z[row],r[row],corr[row]);oracle_stats=Stats.from_rows(z,corr)
        a=sparse_head_from_stats(revised,width=z.shape[1],support=min(NEW_SUPPORT,z.shape[1]),bias=False)
        b=sparse_head_from_stats(oracle_stats,width=z.shape[1],support=min(NEW_SUPPORT,z.shape[1]),bias=False)
        revision={"status":"actual_fixed_suffix_row_correction","indices_exact":bool(np.array_equal(a.indices,b.indices)),
                  "weights_max_error":float(np.max(np.abs(a.weights-b.weights))),"cross_max_error":float(np.max(np.abs(revised.cross-oracle_stats.cross))),
                  "old_head_unchanged":local.old is old_head}
    return {"seed":seed,"mode":mode,"world":world,"split_sizes":{k:len(v[0])for k,v in ds.items()},
            "growth":growth,"metrics":results,"edge":{"raw_count":len(raw_edges),"confirmed_count":len(edge_confirm),
                  "raw_false":false(raw_edges),"confirmed_false":false(edge_confirm),"designed_false_train_candidate":(0,6)in raw_edges,
                  "designed_false_confirmed":(0,6)in edge_confirm,"witness_receipts":receipt,
                  "high_order_raw_closure":metrics(ps,y,t_old,raw_edges)["closed"],"high_order_confirmed_closure":metrics(ps,y,t_old,edge_confirm)["closed"]},
             "dense_incremental_vs_replay":{"gram_max":float(np.max(np.abs(dense_stats.gram-dense_oracle.gram))),
              "cross_max":float(np.max(np.abs(dense_stats.cross-dense_oracle.cross))),
              "coef_max":float(np.max(np.abs(dense_stats.solve()-dense_oracle.solve())))},
             "revision":revision}


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    start=time.perf_counter();rows=[]
    for world in WORLDS:
        for mode in MODES:
            for seed in SEEDS:
                r=run(seed,mode,world);rows.append(r);print(world,mode,seed,"done",flush=True)
    a.out.write_text(json.dumps({"protocol":"hierarchy-waveA2","rows":rows,"wall_s":time.perf_counter()-start},indent=2,allow_nan=False))
if __name__=="__main__":main()
