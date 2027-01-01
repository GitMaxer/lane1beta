"""Independent mixed block geometry benchmark, synthetic external laws only."""
from __future__ import annotations
import argparse,json,lzma
from pathlib import Path
from collections import Counter
from time import perf_counter
from hashlib import sha256
import numpy as np
from scipy.optimize import linear_sum_assignment
from .adaptive_chart_blocks import acquire_variable_chart,compile_variable_path
from .latent_chart import acquire_latent_chart
from .local_unitary import LocalUnitary,role_groups,_procrustes,givens
from .benchmark_local_unitary import random_unitary,addnoise
from .benchmark_latent_chart import test_paths
from .benchmark_phasors import median_us
from .learn_phase import relative_error,row_keys
from .phasors import pack_complex,unpack_real

SEEDS=(13709,13711,13721,13723)
LAWS=('mixed','pair','block4','large','weak_mixed','commuting','unrelated','global','partial_outlier')
NOISE=(0.,.10,.25)
SIZES={'mixed':(1,2,3,4,8,1,2,3,4,4),'pair':(2,)*16,'block4':(4,)*8,'large':(8,)*4,
       'weak_mixed':(1,2,3,4,8,1,2,3,4,4),'commuting':(1,)*32,'unrelated':(2,)*16,
       'mixed_alt':(1,1,2,3,5,6,7,7),'mixed_alt2':(1,1,1,1,2,3,5,5,6,7),'global':(32,),'partial_outlier':(1,2,3,4,8,1,2,3,4,4)}
N=32; OPS=4; FIT=96; CAL=64; HELD=128


def world(rng,law,opcount=OPS):
    groups=role_groups(SIZES[law]); q=random_unitary(rng,N);bank={}
    for i in range(opcount):
        if law=='global':w=random_unitary(rng,N)
        else:
            mats=[]
            for g in groups:
                # Weak law: almost diagonal but small genuine interactions.
                if law=='weak_mixed':
                    m=np.diag(np.exp(1j*rng.uniform(-np.pi,np.pi,len(g))))
                    for j in range(len(g)-1):
                        b=np.eye(len(g),dtype=complex);b[np.ix_((j,j+1),(j,j+1))]=givens(.035,rng.uniform(-np.pi,np.pi));m=m@b
                else:m=random_unitary(rng,len(g))
                mats.append(m)
            ww=LocalUnitary(groups,tuple(mats)).as_dense()
            qq=random_unitary(rng,N)if law=='unrelated'or(law=='partial_outlier'and i==opcount-1)else q
            w=qq@ww@qq.conj().T
        bank[str(i)]=w
    return bank,q,groups


def source_rows(rng,bank,sigma,n=FIT,m=CAL):
    x=rng.normal(size=(n,N))+1j*rng.normal(size=(n,N)); c=rng.normal(size=(m,N))+1j*rng.normal(size=(m,N));h=rng.normal(size=(HELD,N))+1j*rng.normal(size=(HELD,N))
    f={k:(x,addnoise(rng,x@w,sigma))for k,w in bank.items()}; cal={k:(c,addnoise(rng,c@w,sigma))for k,w in bank.items()}
    return f,cal,h


def overlap(model,q,groups):
    # Ex-post projector diagnostic including size-mismatch, not selection.
    a=model.basis.conj().T@q
    z=np.array([[float(np.sum(abs(a[np.ix_(g,h)])**2))for h in groups]for g in model.local[0].groups]);i,j=linear_sum_assignment(z,maximize=True)
    return float(z[i,j].sum()/N)


def run_condition(rng,seed,law,sigma,opcount=OPS,fit=FIT,cal=CAL,budget=192,timing=False):
    bank,q,groups=world(rng,law,opcount);f,c,h=source_rows(rng,bank,sigma,fit,cal);r={'law':law,'noise':sigma,'opcount':opcount,'fit':fit,'cal':cal,'true_sizes':sorted(map(len,groups)),'budget':budget,'models':{}}
    # Reproducible generator + exact array digests: no hidden operator or
    # HELD outcome is given to acquisition. Hash the entire observed pairs.
    def digest(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    r['receipt_sha256']={'true_bank':{k:digest(w)for k,w in bank.items()},'fit':{k:[digest(x),digest(y)]for k,(x,y)in f.items()},'cal':{k:[digest(x),digest(y)]for k,(x,y)in c.items()},'held_input':digest(h)}
    assert not(set(row_keys(h))&{v for x,_ in list(f.values())+list(c.values())for v in row_keys(x)})
    dense={k:_procrustes(*f[k])[0]for k in bank}
    def apply_dense(x,path):
        for k in path:x=x@dense[k]
        return x
    rr=r['models'];rr['dense']={'status':'qualified','path':test_paths(apply_dense,bank,h),'cal_errors':{k:relative_error(c[k][1],c[k][0]@w)for k,w in dense.items()},'bank_bytes':opcount*N*N*16}
    for mode in ('adaptive',2,4):
        a=acquire_variable_chart(f,c,seed=seed,mode=mode,operator_budget=budget,bank_byte_budget=16*N*N+opcount*(16*budget+8*N)); d=dict(a.diagnostics);d['status']=a.status;rr[str(mode)]=d
        model=a.model;d['path']=test_paths(None if model is None else model.apply_path,bank,h)
        if model is not None:
            d['projector_overlap']=overlap(model,q,groups);p=('0','1','2','3')
            y=model.apply_path(h,p);d['inverse_error']=relative_error(h,model.apply_path(y,p,inverse=True));d['real64_interface_error']=relative_error(y,unpack_real(model.apply_real(pack_complex(h),p)))
            fused=compile_variable_path(model,p);d['fused_error']=relative_error(y,fused.apply(h));d['fused_inverse_error']=relative_error(h,fused.apply(y,inverse=True));d['fused_bytes']=fused.additional_bytes
            d['bank_dof']=N*N+opcount*d['local_dof'];d['product_break_even_length']=2*N*N/(N*N-d['local_dof'])
            if timing and mode=='adaptive':
                ts=[]
                for L in (1,2,4,8,16,32):
                    path=tuple(str(i%opcount)for i in range(L));cache=compile_variable_path(model,path)
                    densef=dense[path[0]].copy()
                    for k in path[1:]:densef=densef@dense[k]
                    ts.append({'length':L,'chart_products':model.products(path),'dense_products':L*N*N,
                      'local_compose_products':(L-1)*sum(len(g)**3 for g in model.local[0].groups),
                      'chart_batch128_us':median_us(lambda:model.apply_path(h,path),9),
                      'chart_compiled_batch128_us':median_us(lambda:cache.apply(h),9),
                      'chart_compile_us':median_us(lambda:compile_variable_path(model,path),9),
                      'dense_batch128_us':median_us(lambda:apply_dense(h,path),9),
                      'dense_compiled_batch128_us':median_us(lambda:h@densef,9)})
                d['timings']=ts
    return r


def timing_audit(seed,law):
    rng=np.random.default_rng(seed);bank,q,groups=world(rng,law,8); f,c,h=source_rows(rng,bank,.25)
    a=acquire_variable_chart(f,c,seed=seed,operator_budget=192,bank_byte_budget=16*N*N+8*(16*192+8*N));m=a.model
    if m is None:return {'seed':seed,'law':law,'status':a.status}
    # Compare identical learned operator geometry rather than two fitted
    # models; materialize dense-equivalents explicitly and charge their bank.
    raw={k:m.dense_equivalent(k)for k in m.names}; rows=[]
    for L in (1,2,4,8,16,32):
        path=tuple(str(i%8)for i in range(L));cache=compile_variable_path(m,path)
        def fuse_dense():
            out=raw[path[0]].copy()
            for k in path[1:]:out=out@raw[k]
            return out
        df=fuse_dense()
        exact=m.apply_path(h,path);fast=cache.apply_checked(h);ref=h@df
        r={'L':L,'exact_dense_error':relative_error(exact,ref),'fast_error':relative_error(exact,fast),'inverse_error':relative_error(h,cache.apply_checked(fast,inverse=True)),
           'local_cache_bytes':cache.additional_bytes,'dense_cache_bytes':df.nbytes,'local_cold_us':median_us(lambda:compile_variable_path(m,path),31),
           'dense_cold_us':median_us(fuse_dense,31),'local_cold_products':(L-1)*sum(len(g)**3 for g in m.local[0].groups),'dense_cold_products':(L-1)*N**3,
           'chart_hot_products_per_row':2*N*N+m.local[0].dof,'dense_hot_products_per_row':N*N}
        for n in (1,16,128):
            x=h[0]if n==1 else h[:n]
            r[f'local_old_hot_{n}_us']=median_us(lambda:cache.apply(x),31)
            r[f'local_checked_hot_{n}_us']=median_us(lambda:cache.apply_checked(x),31)
            r[f'dense_hot_{n}_us']=median_us(lambda:x@df,31)
        rows.append(r)
    return {'seed':seed,'law':law,'status':'qualified','sizes':list(map(len,m.local[0].groups)),'chart_bytes':m.parameter_nbytes,'dense_bytes':sum(w.nbytes for w in raw.values()),'timing':rows}


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--laws',nargs='+',default=list(LAWS));p.add_argument('--noise',type=float,nargs='+',default=list(NOISE));p.add_argument('--output',type=Path,required=True);p.add_argument('--scale',action='store_true');p.add_argument('--timing-audit',action='store_true');a=p.parse_args()
    if a.timing_audit:
        records=[timing_audit(seed,law)for seed in a.seeds for law in a.laws]
        a.output.write_bytes(lzma.compress((json.dumps({'scope':'same learned geometry; synthetic CPU compiled paths','records':records},allow_nan=False,separators=(',',':'))+'\n').encode()));return
    rows=[]
    for seed in a.seeds:
        rng=np.random.default_rng(seed);records=[]
        if a.scale:
            for law in a.laws:
                for n,m,ops,b in ((192,128,4,192),(96,64,8,192),(96,64,16,192),(96,64,4,128),(96,64,4,96),(96,64,4,256)):
                    records.append(run_condition(rng,seed,law,.25,ops,n,m,b,timing=True))
        else:
            for law in a.laws:
                for sigma in a.noise: records.append(run_condition(rng,seed,law,sigma,timing=(law=='mixed'and sigma==0)))
        rows.append({'seed':seed,'conditions':records});payload={'scope':'synthetic known law, hidden from FIT learner; no native ticks','seeds':rows};raw=(json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n').encode();a.output.write_bytes(lzma.compress(raw)if a.output.suffix=='.xz'else raw)
        print(seed,'done',[(r['law'],r['noise'],r['models']['adaptive']['status'],r['models']['adaptive'].get('block_sizes'))for r in records],flush=True)
if __name__=='__main__':main()
