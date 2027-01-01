"""Independent-seed latent chart operator bank benchmark (NumPy CPU).

Truth chart is never supplied to acquisition; projector agreement is an
ex-post diagnostic. FIT independently selects candidate basis; CAL gates it.
"""
from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from .latent_chart import acquire_latent_chart
from .local_unitary import LocalUnitary,givens
from .benchmark_local_unitary import random_unitary,fit_family,addnoise
from .benchmark_phasors import cleanup,median_us
from .learn_phase import relative_error

WIDTH=32
SEEDS=(12809,12821,12823,12829,12841,12853,12889,12893)
LAWS=("shared_pair","shared_commuting","unrelated_pair","dense_global","shared_block4","shared_weakpair","partial_outlier")
NOISE=(0.,.05,.15,.25,.5)
OPCOUNT=4
FIT,CAL,HELD=64,32,128
PATHS=(("0","1"),("1","0"),("0","2","1"),("3","1","2","0"))

def pair_law(rng,groups,weak=False):
    mats=[]
    for group in groups:
        if len(group)==2:
            theta=rng.uniform(.025,.075)if weak else rng.uniform(.40,1.10)
            a=np.exp(1j*rng.uniform(-np.pi,np.pi,2));b=np.exp(1j*rng.uniform(-np.pi,np.pi,2))
            mats.append(a[:,None]*givens(theta,rng.uniform(-np.pi,np.pi))*b)
        else:mats.append(random_unitary(rng,len(group)))
    return LocalUnitary(groups,tuple(mats)).as_dense()


def world(rng,name,opcount=OPCOUNT):
    q=random_unitary(rng,WIDTH)
    block=4 if name=="shared_block4"else 2
    groups=tuple(tuple(range(i,i+block))for i in range(0,WIDTH,block))
    bank={}
    for i in range(opcount):
        if name=="dense_global":
            w=random_unitary(rng,WIDTH)
        elif name=="shared_commuting":
            w=q@np.diag(np.exp(1j*rng.uniform(-np.pi,np.pi,WIDTH)))@q.conj().T
        else:
            local=pair_law(rng,groups,name=="shared_weakpair")
            qq=random_unitary(rng,WIDTH)if name=="unrelated_pair"or(name=="partial_outlier"and i==opcount-1)else q
            w=qq@local@qq.conj().T
        bank[str(i)]=w
    return bank,q,groups


def rows_for(rng,bank,fit,cal,noise):
    f={};c={}
    for k,w in bank.items():
        f[k]=(fit,addnoise(rng,fit@w,noise))
        c[k]=(cal,addnoise(rng,cal@w,noise))
    return f,c


def sequential(bank,x,path):
    for k in path:x=x@bank[k]
    return x


def sequential_op(bank,x,path):
    for k in path:x=bank[k].apply(x)
    return x


def test_paths(predict,truth,h):
    if predict is None:return {"status":"abstain","held_rows":len(h)*len(PATHS),"cleanup":0}
    p=[predict(h,path)for path in PATHS]
    t=[sequential(truth,h,path)for path in PATHS]
    return {"status":"qualified","held_rows":len(h)*len(PATHS),
      "cleanup":sum(cleanup(a,b)for a,b in zip(p,t)),
      "mean_relative_error":float(np.mean([relative_error(b,a)for a,b in zip(p,t)])),
      "max_gram_relative_error":max(relative_error(h@h.conj().T,a@a.conj().T)for a in p),
      "pair_order_correct":int(np.sum(np.linalg.norm(p[0]-t[0],axis=1)<np.linalg.norm(p[0]-t[1],axis=1)))+
                           int(np.sum(np.linalg.norm(p[1]-t[1],axis=1)<np.linalg.norm(p[1]-t[0],axis=1)))}


def model_record(a):
    return {k:v for k,v in vars(a).items()if k!="model"}


def projector_overlap(model,q,groups):
    if len(model.local[0].groups)!=len(groups):return None
    d=model.basis.conj().T@q
    a=np.stack([[np.sum(abs(d[np.ix_(g,h)])**2)/len(h)for h in groups]for g in model.local[0].groups])
    i,j=linear_sum_assignment(a,maximize=True)
    return {"mean":float(np.mean(a[i,j])),"min":float(np.min(a[i,j]))}


def compare(rng,seed,name,sigma,bank,q,groups,x,c,h,attempts=16,timing=False,legacy=False):
    f,cal=rows_for(rng,bank,x,c,sigma)
    a=acquire_latent_chart(f,cal,seed=seed,attempts=attempts,
        method="spectral"if legacy else"hybrid",enforce_commutator_witness=not legacy)
    rec={"law":name,"noise":sigma,"chart":model_record(a)}
    model=a.model
    rec["chart"]["path"]=test_paths(model.apply_path if model is not None else None,bank,h)
    if model is not None:
        p=model.apply_path(h,PATHS[-1])
        rec["chart"]["inverse_error"]=relative_error(h,model.apply_path(p,PATHS[-1],inverse=True))
        rec["chart"]["basis_storage_bytes"]=model.basis.nbytes
        rec["chart"]["bank_storage_bytes"]=model.parameter_nbytes
        rec["chart"]["dense_bank_storage_bytes"]=model.dense_reference_nbytes
        if name in ("shared_pair","shared_weakpair"):
            rec["chart"]["projector_overlap"]=projector_overlap(model,q,groups)
    for family in ("monomial","pairs_witnessed","dense_global"):
        ops={}; diagnostics={}
        for k in bank:
            op,r=fit_family(family,*f[k],*cal[k])
            diagnostics[k]=r
            if op is not None:ops[k]=op
        predict=(lambda v,p:sequential_op(ops,v,p))if len(ops)==len(bank)else None
        rec[family]={"operators":diagnostics,"path":test_paths(predict,bank,h)}
        if family=="dense_global"and model is not None and len(ops)==len(bank) and timing:
            raw={k:o.as_dense()for k,o in ops.items()}
            rows=[]
            for length in (1,2,3,4,8,16):
                path=tuple(str(i%len(bank))for i in range(length))
                # Same fixed path fused control (cold construction separately).
                fused=np.eye(WIDTH,dtype=np.complex128)
                for k in path:fused=fused@raw[k]
                def fuse():
                    result=raw[path[0]].copy()
                    for k in path[1:]:result=result@raw[k]
                    return result
                rows.append({"length":length,"chart_products":model.products(path),"dense_products":length*WIDTH**2,
                  "chart_single_us":median_us(lambda:model.apply_path(h[0],path),31),
                  "dense_single_us":median_us(lambda:sequential(raw,h[0],path),31),
                  "dense_fused_single_us":median_us(lambda:h[0]@fused,31),
                  "dense_fuse_construction_us":median_us(fuse,31),
                  "chart_batch128_us":median_us(lambda:model.apply_path(h,path),15),
                  "dense_batch128_us":median_us(lambda:sequential(raw,h,path),15)})
            rec["timing"]=rows
    return rec


def run(seed,legacy=False):
    rng=np.random.default_rng(seed); rows=[]
    for name in LAWS:
        bank,q,groups=world(rng,name)
        z=rng.normal(size=(FIT+CAL+HELD,WIDTH))+1j*rng.normal(size=(FIT+CAL+HELD,WIDTH))
        x,c,h=z[:FIT],z[FIT:FIT+CAL],z[FIT+CAL:]
        for sigma in NOISE:
            rows.append(compare(rng,seed,name,sigma,bank,q,groups,x,c,h,timing=name=="shared_pair"and sigma==0,legacy=legacy))
    return {"seed":seed,"conditions":rows}


def scale(seed,legacy=False):
    rng=np.random.default_rng(seed);rows=[]
    for opcount in (2,4,8,16):
        bank,q,groups=world(rng,"shared_pair",opcount)
        for sigma in (.05,.15,.25):
            for n,m in ((64,32),(256,128)):
                z=rng.normal(size=(n+m+HELD,WIDTH))+1j*rng.normal(size=(n+m+HELD,WIDTH))
                x,c,h=z[:n],z[n:n+m],z[n+m:]
                f,cal=rows_for(rng,bank,x,c,sigma)
                r=acquire_latent_chart(f,cal,seed=seed,attempts=24,method="spectral"if legacy else"hybrid",
                    enforce_commutator_witness=not legacy)
                a=model_record(r)
                a.update({"opcount":opcount,"sigma":sigma,"fit":n,"cal":m})
                if r.model is not None:
                    # Fresh unseen paths valid for all bank sizes.
                    p=tuple(str(i%opcount)for i in range(8));pred=r.model.apply_path(h,p);target=sequential(bank,h,p)
                    a.update({"held_rel_error":relative_error(target,pred),"projector_overlap":projector_overlap(r.model,q,groups),
                      "chart_bytes":r.model.parameter_nbytes,"dense_bytes":r.model.dense_reference_nbytes,
                      "path_products_chart":r.model.products(p),"path_products_dense":len(p)*WIDTH**2})
                rows.append(a)
    return {"seed":seed,"conditions":rows}


def fused(seed):
    rng=np.random.default_rng(seed)
    bank,q,groups=world(rng,"shared_pair",8)
    z=rng.normal(size=(64+32+128,WIDTH))+1j*rng.normal(size=(64+32+128,WIDTH))
    x,c,h=z[:64],z[64:96],z[96:]
    f,cal=rows_for(rng,bank,x,c,.15)
    a=acquire_latent_chart(f,cal,seed=seed)
    assert a.model is not None
    model=a.model
    # Compare identical geometry / learned chart operators, not a separately
    # fitted dense transformation, to isolate backend implementation cost.
    raw={k:model.dense_equivalent(k)for k in model.names}
    rows=[]
    for length in (1,2,3,4,8,16,32):
        path=tuple(str(i%len(bank))for i in range(length))
        def fuse_dense():
            out=raw[path[0]].copy()
            for k in path[1:]:out=out@raw[k]
            return out
        dense_fused=fuse_dense()
        compiled=model.compile_path(path)
        exact=model.apply_path(h,path)
        cold=model.apply_path_fused(h,path)
        np.testing.assert_allclose(cold,exact,atol=2e-12)
        np.testing.assert_allclose(compiled.apply(h),exact,atol=2e-12)
        np.testing.assert_allclose(h@dense_fused,exact,atol=2e-12)
        row={"length":length,"cold_fused_products_single":model.fused_products(path),
          "sequential_chart_products_single":model.products(path),"sequential_dense_products_single":length*WIDTH**2,
          "local_compiled_extra_bytes":compiled.additional_bytes,"dense_compiled_extra_bytes":dense_fused.nbytes,
          "cold_dense_fuse_us":median_us(fuse_dense,31),"cold_chart_compile_us":median_us(lambda:model.compile_path(path),31),
          "cold_chart_fused_apply_us":median_us(lambda:model.apply_path_fused(h[0],path),31),
          "chart_sequential_apply_us":median_us(lambda:model.apply_path(h[0],path),31),
          "chart_compiled_apply_us":median_us(lambda:compiled.apply(h[0]),31),
          "dense_sequential_apply_us":median_us(lambda:sequential(raw,h[0],path),31),
          "dense_compiled_apply_us":median_us(lambda:h[0]@dense_fused,31),
          "dense_cold_fused_apply_us":median_us(lambda:h[0]@fuse_dense(),31),
          "chart_batch128_cold_fused_us":median_us(lambda:model.apply_path_fused(h,path),15),
          "dense_batch128_cold_fused_us":median_us(lambda:h@fuse_dense(),15),
          "max_relative_error":max(relative_error(exact,cold),relative_error(exact,compiled.apply(h)),relative_error(exact,h@dense_fused))}
        rows.append(row)
    return {"seed":seed,"bank_storage_bytes":model.parameter_nbytes,"dense_storage_bytes":model.dense_reference_nbytes,"conditions":rows}


def weak_check(seed):
    rng=np.random.default_rng(seed);rows=[]
    for law in ("shared_commuting","shared_weakpair"):
        bank,q,groups=world(rng,law)
        for sig in (0.,.05,.15):
            for n,m in ((64,32),(256,128)):
                z=rng.normal(size=(n+m+HELD,WIDTH))+1j*rng.normal(size=(n+m+HELD,WIDTH))
                x,c,h=z[:n],z[n:n+m],z[n+m:]
                f,cal=rows_for(rng,bank,x,c,sig)
                r=acquire_latent_chart(f,cal,seed=seed,min_pair_energy=.001)
                row=model_record(r)
                row.update({"law":law,"sigma":sig,"fit":n,"cal":m,
                    "path":test_paths(r.model.apply_path if r.model else None,bank,h)})
                if r.model is not None and law=="shared_weakpair":
                    row["projector_overlap"]=projector_overlap(r.model,q,groups)
                rows.append(row)
    return {"seed":seed,"conditions":rows}



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("latent_chart_evidence.json"))
    parser.add_argument("--scale",action="store_true")
    parser.add_argument("--fused",action="store_true")
    parser.add_argument("--weak",action="store_true")
    parser.add_argument("--legacy-spectral",action="store_true",help="diagnostic reproduction of known-failing V1")
    args=parser.parse_args()
    if args.legacy_spectral and (args.fused or args.weak):parser.error("legacy only valid for base/scale")
    runner=(lambda s:scale(s,args.legacy_spectral))if args.scale else fused if args.fused else weak_check if args.weak else (lambda s:run(s,args.legacy_spectral))
    rows=[runner(s)for s in args.seeds]
    args.output.write_text(json.dumps({"method":"detached operator charts, complex32=real64", "scale":args.scale,"fused":args.fused,"weak":args.weak,"legacy_spectral":args.legacy_spectral,
       "seeds":rows},indent=2,allow_nan=False)+"\n")
    print(f"{len(rows)} seeds, {sum(len(s['conditions'])for s in rows)} trials; {args.output}")
if __name__=="__main__":main()
