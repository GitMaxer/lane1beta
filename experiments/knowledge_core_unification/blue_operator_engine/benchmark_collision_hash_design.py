"""Owner-disjoint FIT/CAL/HELD collision-aware separable hash research.
Actual archived C and actual typed HKB external observations; detached novel
role recombinations, stationary and support-shift controls. No native ticks,
no supervised targets for hash choices, no hidden target solver.
"""
from __future__ import annotations
import argparse,json,lzma,collections,statistics,platform
from pathlib import Path
from hashlib import sha256
import numpy as np
from .collision_hash_design import (
    DIMS,PAIRS,WIDTHS,roles,outer_blocks,outer_full,make_candidate,ReserveGeneration,
    hash_scalar,pressure,apply_hash)
from .test_hkb_query_lease import typed_fixture
from .hkb_adaptive_path import pack_field
from .engine import KnowledgeFrame

NOISE=(.03,.12,.30)
N=96
N_FIT=96
STEPS=192
RESTARTS=2

def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def need(ok,msg):
    if not ok:raise AssertionError(msg)

def load_c(folder):
    inv={};files={}
    p=folder/'query_session_evidence.json.xz';files[p.name]=sha256(p.read_bytes()).hexdigest();r=json.loads(lzma.decompress(p.read_bytes()))
    for owner in r['owners']:
        a=[];seen=set()
        for seq in owner['sequences']:
            h=np.array(seq['frame_h'],dtype=np.float64);pin=KnowledgeFrame(h).identity;need(pin==seq['analysis']['cases'][0]['frame_identity'],'exact archived actual C frame')
            if pin not in seen:seen.add(pin);a.append(h)
        inv[owner['seed']]=np.stack(a)
    p=folder/'native_phasor_evidence.xz';files[p.name]=sha256(p.read_bytes()).hexdigest();r=json.loads(lzma.decompress(p.read_bytes()))
    for owner in r:
        a=[]
        for row in owner['rows']:
            h=np.asarray(row['h'],dtype=np.float64);need(sha(h)==row['h_digest'],'exact archived phasor C')
            a.append(h)
        inv[owner['seed']]=np.stack(a)
    return inv,files

def typed_owner(seed):
    body,records,pairs,fit,cal,held,_,_=typed_fixture(seed,counts=(2,2,24))
    frames=np.stack([pack_field(x.before)for x in held])
    return frames,digest_body(body),[x.pins for x in held]

def digest_body(body):return sha256(body.dumps()).hexdigest()

def synthetic(seed,shift=False,n=40):
    rng=np.random.default_rng(seed);blocks=[]
    for j,d in enumerate(DIMS):
        pool=np.arange(d//2,d)if shift else np.arange(d//2)
        # Repeated high-energy support and signed covariance, not labels.
        w=np.linspace(3.,.5,len(pool));w=w/w.sum();x=np.zeros((n,d))
        for i in range(n):
            k=min(5,len(pool));chosen=rng.choice(pool,k,replace=False,p=w)
            latent=rng.normal();v=latent*np.linspace(.5,1.4,k)+rng.normal(0,.35,k)
            x[i,chosen]=v;norm=np.linalg.norm(x[i]);x[i]/=max(norm,1e-12)
        blocks.append(x)
    return np.concatenate(blocks,axis=1)

def compose(pool,seed,n=N,forbidden=()):
    """New combinations of observed role blocks; indices only for evaluation.
    Twelve local clusters share two roles and vary the third, generating
    near alternatives. No candidate-dependent selection or labels in FIT.
    """
    rng=np.random.default_rng(seed);f=roles(pool);Nsrc=len(pool);used=set(tuple(x)for x in forbidden);rows=[];keys=[];dropped=0
    def add(key):
        nonlocal dropped
        key=tuple(map(int,key))
        if key in used:return
        used.add(key);x=np.concatenate([f[j][k]for j,k in enumerate(key)])
        if not any(np.any(a!=0)for a in outer_blocks(x[None,:])):dropped+=1;return
        rows.append(x);keys.append(key)
    for g in range((n+7)//8):
        base=rng.integers(Nsrc,size=3);j=g%3
        for k in rng.choice(Nsrc,min(8,Nsrc),replace=False):
            x=base.copy();x[j]=k;add(x)
            if len(rows)>=n:break
        if len(rows)>=n:break
    for _ in range(n*64):
        if len(rows)>=n:break
        add(rng.integers(Nsrc,size=3))
    need(len(rows)==n,'novel composition panel')
    return np.stack(rows),dict(seed=seed,tuples=keys,all_zero_dropped=dropped)

def noises(fr,seed):
    rng=np.random.default_rng(seed);out={}
    for level in NOISE:
        x=roles(fr);noisy=[]
        for a in x:
            sigma=np.linalg.norm(a,axis=1,keepdims=True)*level/np.sqrt(a.shape[1]);noisy.append(a+rng.normal(size=a.shape)*sigma)
        out[str(level)]=np.concatenate(noisy,axis=1)
    return out

def cosmatrix(a,b):
    return (a@b.T)/np.maximum(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:],1e-30)

def kernel_metrics(explicit,encoded):
    K=explicit@explicit.T;L=encoded@encoded.T;den=max(float(np.linalg.norm(K)),1e-30);norm=np.diag(K);pred=np.diag(L)
    dr=np.abs(pred-norm)/np.maximum(norm,1e-30);a=cosmatrix(explicit,explicit);b=cosmatrix(encoded,encoded);off=np.triu_indices(len(explicit),1);diff=np.abs(a[off]-b[off]);false_low=a[off]<.8
    aa=a.copy();bb=b.copy();np.fill_diagonal(aa,-np.inf);np.fill_diagonal(bb,-np.inf)
    return dict(kernel_rel=float(np.linalg.norm(L-K)/den),norm_rel_median=float(np.median(dr)),norm_rel_p95=float(np.quantile(dr,.95)),cos_mae=float(np.mean(diff)),cos_p95=float(np.quantile(diff,.95)),
        false_near=int(np.sum(false_low&(b[off]>.95))),false_near_den=int(np.sum(false_low)),nearest_neighbor_agreement=int(np.sum(aa.argmax(1)==bb.argmax(1))),n=len(explicit),distinct_explicit=len({x.tobytes()for x in explicit}),distinct_encoded=len({x.tobytes()for x in encoded}))

def retrieval(g,q):
    score=cosmatrix(q,g);p=np.argmax(score,axis=1);correct=p==np.arange(len(g))
    ties=np.sum(np.isclose(score,score.max(1,keepdims=True),rtol=0,atol=1e-12),axis=1)>1
    return correct,p,ties

def gallery(fr,seed):
    qs=noises(fr,seed);outer=outer_full(fr);r={}
    for k,q in qs.items():
        good,p,ties=retrieval(outer,outer_full(q));r[k]=dict(correct=int(good.sum()),ties=int(ties.sum()),pred=p.tolist(),good=good)
    return outer,qs,r

def evaluate(model,fr,eval_seed,base=None,known=True):
    explicit,qs,ref=gallery(fr,eval_seed)if base is None else base;z=model.encode(fr);need(z.shape==(len(fr),model.width),'fixed representation budget')
    km=kernel_metrics(explicit,z);retr={}
    for level,q in qs.items():
        good,p,ties=retrieval(z,model.encode(q));r=ref[level];retr[level]=dict(correct=int(good.sum()),ties=int(ties.sum()),n=len(fr),exact_reference=int(r['correct']),retains_reference=int(np.sum(good&r['good'])),pred=p.tolist(),reference_pred=r['pred'])
    out=dict(kernel=km,retrieval=retr,model_pin=model.pin,output_sha=sha(z))
    if known and hasattr(model,'projectors'):out.update(known_factor=conditioning(model,fr),collision=collision_metrics(model,fr),cost=model.cost(fr),hash_exact=hash_exact(model,fr))
    return out

def conditioning(model,fr):
    f=roles(fr);vals=[];ranks=[];skipped=0
    for proj,(i,j)in zip(model.projectors,PAIRS,strict=True):
        p,q=proj.input_dims
        for a in f[i][:8]:
            norm=np.linalg.norm(a)
            if norm<1e-30:skipped+=1;continue
            z=(a[None,:,None]*np.eye(q)[:,None,:]).reshape(q,p*q);sv=np.linalg.svd(proj.apply(z),compute_uv=False)/norm
            ranks.append((int(np.sum(sv>1e-10)),q));vals.append(sv)
        for b in f[j][:8]:
            norm=np.linalg.norm(b)
            if norm<1e-30:skipped+=1;continue
            z=(np.eye(p)[:,:,None]*b[None,None,:]).reshape(p,p*q);sv=np.linalg.svd(proj.apply(z),compute_uv=False)/norm
            ranks.append((int(np.sum(sv>1e-10)),p));vals.append(sv)
    cond=[float(s[0]/s[-1])for s in vals if s[-1]>1e-10];mins=[float(s[-1])for s in vals]
    return dict(panels=len(vals),skipped_zero=skipped,rank_deficient=sum(a<b for a,b in ranks),min_normalized_sv_p05=float(np.quantile(mins,.05))if mins else None,finite_condition_median=float(np.median(cond))if cond else None,finite_condition_p95=float(np.quantile(cond,.95))if cond else None)

def collision_metrics(model,fr):
    out=[]
    for z,p in zip(outer_blocks(fr),model.projectors,strict=True):
        mass=np.mean(z*z,axis=0);mass=mass/mass.sum()if mass.sum()>0 else np.full(z.shape[1],1/z.shape[1]);r=[]
        for h in p.hashes:
            ix,_=hash_scalar(h);c=np.bincount(ix,minlength=h.width);r.append(dict(weighted_collision_pressure=pressure(ix,h.width,mass),occupied=int(np.count_nonzero(c)),colliding_coordinate_pairs=int(np.sum(c*(c-1)//2)),max_bucket=int(c.max())))
        out.append(r)
    return out

def hash_exact(model,fr):
    f=roles(fr);z=outer_blocks(fr);n=bit=0;worst=0.
    for proj,(i,j),block in zip(model.projectors,PAIRS,z,strict=True):
        for h in proj.hashes:
            a=apply_hash(h,block);b=np.stack([h.bind(x,y,'outer')for x,y in zip(f[i],f[j])])
            for u,v in zip(a,b):bit+=u.tobytes()==v.tobytes();n+=1
            worst=max(worst,float(np.max(abs(a-b))))
    need(worst<=1e-12,'independent explicit outer sketch parity')
    return dict(rows=n,bitwise=bit,max_abs=worst)

def descriptor(model):
    out=[]
    for p in model.projectors:
        out.append(dict(name=p.name,input_dims=p.input_dims,width=p.width,scale=p.scale,pin=p.pin,nbytes=p.nbytes,
            hashes=[dict(left_hash=h.left_hash.tolist(),right_hash=h.right_hash.tolist(),left_sign=h.left_sign.tolist(),right_sign=h.right_sign.tolist(),width=h.width)for h in p.hashes],
            matrix_sha=sha(p.matrix)if p.matrix is not None else None,coordinates=p.coordinates.tolist()if p.coordinates is not None else None))
    return dict(pin=model.pin,nbytes=model.nbytes,width=model.width,pairs=out)

def domain_sources(folder):
    c,files=load_c(folder);domains={}
    domains['native_c']=dict(fit=(12149,c[12149]),cal=(13411,c[13411]),held={'owner12157':(12157,c[12157]),'owner13417':(13417,c[13417])},reserve_new=(12149,c[12149]),reserve_scope='same FIT source owner new recombinations only for dense mathematical refusal; no held data admitted',archive_sha=files)
    tt={s:typed_owner(s)for s in (14071,14073,14079,14083,14085)}
    domains['typed_hkb']=dict(fit=(14071,tt[14071][0]),cal=(14073,tt[14073][0]),held={'owner14079':(14079,tt[14079][0]),'owner14083':(14083,tt[14083][0])},reserve_new=(14085,tt[14085][0]),reserve_scope='independent new observed typed owner',body_factual={str(s):dict(body_sha=t[1],pins=t[2])for s,t in tt.items()})
    domains['structured_shift']=dict(fit=(14101,synthetic(14101)),cal=(14103,synthetic(14103)),held={'stationary14107':(14107,synthetic(14107)),'stationary14109':(14109,synthetic(14109)),'shift14111':(14111,synthetic(14111,True)),'shift14113':(14113,synthetic(14113,True))},reserve_new=(14117,synthetic(14117,True)),reserve_scope='new independent complementary-support observations')
    return domains

def trial(name,d,seed):
    fit,fm=compose(d['fit'][1],seed+1,N_FIT);cal,cm=compose(d['cal'][1],seed+2,N);old=np.r_[fit,cal];evals={};held={}
    for i,(tag,(own,pool))in enumerate(d['held'].items()):
        z,m=compose(pool,seed+20+i);held[tag]=(z,m,own);evals[tag]=gallery(z,seed+100+i)
    bnew,bm=compose(d['reserve_new'][1],seed+500,N_FIT,forbidden=fm['tuples']if d['reserve_new'][0]==d['fit'][0]else ())
    widths=[]
    for total,alloc in WIDTHS.items():
        modelseed=seed+total*11;candidate_specs=[(f'random{j}','random',modelseed+j*101)for j in range(4)]+[(f'balanced{j}','balanced',modelseed+1001+j*101)for j in range(4)]+[(k,k,modelseed+2001+j*101)for j,k in enumerate(('support','covariance','multi2','multi4','orthogonal','pca','flat_top'))]
        models={};results={}
        for tag,k,s in candidate_specs:
            m,meta=make_candidate(k,fit,alloc,s,steps=STEPS,restarts=RESTARTS);models[tag]=m
            results[tag]=dict(seed=s,model=descriptor(m),fit_info=meta,fit_kernel=kernel_metrics(outer_full(fit),m.encode(fit)),cal_kernel=kernel_metrics(outer_full(cal),m.encode(cal)),held={})
            for j,(h,(z,_,ow))in enumerate(held.items()):results[tag]['held'][h]=evaluate(m,z,seed+100+j,base=evals[h])
        selected={k:min((tag for tag in models if tag.startswith(k)),key=lambda tag:results[tag]['cal_kernel']['kernel_rel'])for k in ('random','balanced')}
        # Immutable new generation diagnostic: never substitute refit hashes
        # under an old model pin. Same FIT seed, new actual observations.
        original=models['support'];naive,_=make_candidate('support',bnew,alloc,results['support']['seed'],steps=STEPS,restarts=RESTARTS)
        o0=original.encode(old);o1=naive.encode(old);naive_kept=sum(a.tobytes()==b.tobytes()for a,b in zip(o0,o1));need(original.encode(old).tobytes()==o0.tobytes(),'static old representation changed')
        caps=tuple(x//8 for x in alloc);basewidths=tuple(a-b for a,b in zip(alloc,caps));base,meta=make_candidate('balanced',fit,basewidths,modelseed+9901)
        reserve0=ReserveGeneration.initial(base,total,caps,old);prior=reserve0.encode(old);reserve1,added=reserve0.append(bnew);after=reserve1.encode(old)
        old_kept=sum(a.tobytes()==b.tobytes()for a,b in zip(prior,after));need(prior.tobytes()==after.tobytes(),'append broke old bitwise')
        reserve_held={}
        for j,(h,(z,_,ow))in enumerate(held.items()):
            v0=reserve0.encode(z);v1=reserve1.encode(z)
            reserve_held[h]=dict(before=evaluate(reserve0,z,seed+100+j,base=evals[h],known=False),after=evaluate(reserve1,z,seed+100+j,base=evals[h],known=False),
                full_balanced_control=selected['balanced'],same_rows=sum(a.tobytes()==b.tobytes()for a,b in zip(v0,v1)))
        widths.append(dict(total_width=total,allocation=alloc,candidates=results,selected_cal=selected,
            retention=dict(old_admitted=len(old),static_kept=len(old),refit_new_generation_kept=naive_kept,refit_pin=naive.pin,old_hash_pin=original.pin,refit_nbytes=naive.nbytes,
                reserve=dict(base=descriptor(base),caps=caps,serial_before=reserve0.serial,serial_after=reserve1.serial,added=[list(x)for x in added],old_kept=old_kept,eligible_before=[int(np.count_nonzero(~a))for a in reserve0.admitted_support],payload_before=reserve0.nbytes,payload_after=reserve1.nbytes,base_same=reserve0.base.pin==reserve1.base.pin,old_pin=reserve0.pin,new_pin=reserve1.pin,held=reserve_held))))
        print(name,total,'CAL picks',selected,'reserve',sum(map(len,added)),'refit old kept',naive_kept,flush=True)
    return dict(name=name,seed=seed,sources=dict(fit=dict(owner=d['fit'][0],frames=d['fit'][1].tolist(),composition=fm),cal=dict(owner=d['cal'][0],frames=d['cal'][1].tolist(),composition=cm),held={h:dict(owner=ow,frames=d['held'][h][1].tolist(),composition=m,noise_seed=seed+100+i)for i,(h,(z,m,ow))in enumerate(held.items())},reserve_new=dict(owner=d['reserve_new'][0],frames=d['reserve_new'][1].tolist(),composition=bm,scope=d['reserve_scope'])),
        extra_provenance={k:v for k,v in d.items()if k not in ('fit','cal','held','reserve_new','reserve_scope')},widths=widths)

def summary(rows):
    out=[]
    for d in rows:
        a=dict(name=d['name'],widths=[])
        for w in d['widths']:
            c=w['candidates'];tags=list(c)
            h={}
            for owner in next(iter(c.values()))['held']:
                hh={}
                for tag in tags:
                    x=c[tag]['held'][owner];hh[tag]=dict(kernel=x['kernel'],retrieval={l:{k:v for k,v in z.items()if k not in ('pred','reference_pred')}for l,z in x['retrieval'].items()},known_factor=x['known_factor'],cost=x['cost'],hash_exact=x['hash_exact'],nbytes=c[tag]['model']['nbytes'])
                h[owner]=hh
            reserve=w['retention']['reserve'];small={k:v for k,v in reserve.items()if k not in ('base','held')}
            small['held']={owner:dict(before=v['before']['kernel'],after=v['after']['kernel'],same_rows=v['same_rows'],before_retrieval={l:x['correct']for l,x in v['before']['retrieval'].items()},after_retrieval={l:x['correct']for l,x in v['after']['retrieval'].items()})for owner,v in reserve['held'].items()}
            a['widths'].append(dict(total_width=w['total_width'],allocation=w['allocation'],selected_cal=w['selected_cal'],fit_kernel={k:v['fit_kernel']['kernel_rel']for k,v in c.items()},cal_kernel={k:v['cal_kernel']['kernel_rel']for k,v in c.items()},held=h,retention={**{k:v for k,v in w['retention'].items()if k!='reserve'},'reserve':small}))
        out.append(a)
    return dict(domains=out,new_physical_ticks=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args();d=domain_sources(a.folder);rows=[]
    for i,(name,domain)in enumerate(d.items()):
        r=trial(name,domain,14201+i*701);rows.append(r)
        # Save intermediate complete per-domain receipts to preserve negatives.
        (a.folder/f'collision_hash_evidence_{name}.json.xz').write_bytes(lzma.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),preset=6))
    result=summary(rows);(a.folder/'collision_hash_evidence_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('complete',flush=True)
if __name__=='__main__':main()
