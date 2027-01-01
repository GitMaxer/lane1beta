"""Independent conditional inverse tests, actual archived source controls.
TensorSketch compressed measurement only in matched solver comparisons.
Full uncompressed outer contraction is a separately labelled information
baseline, not a reconstruction from the compressed observation.
"""
from __future__ import annotations
import argparse,base64,json,lzma
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from collections import Counter
import numpy as np
from .tensor_sketch import TensorSketch
from .conditional_unbinding import (CoordinateCertificate,SubspaceCertificate,RecoveryCaps,
    prepare_conditional,prepare_dense,induced_dense,prepare_unknown_sparse)
from .engine import KnowledgeFrame

SEEDS=(13911,13913,13921,13931);NOISE=(0.,.01,.05);SAMPLES=3


def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def unit(a):return a/max(float(np.linalg.norm(a)),1e-300)
def packed(a):return {'shape':list(a.shape),'dtype':a.dtype.str,'sha256':sha(a),'data':base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()}


def acquire_all(op,y,cert,known_side='right'):
    out={'structured':prepare_conditional(op,y,cert,known_side=known_side),
         'dense_svd':prepare_dense(op,y,cert,known_side=known_side),
         'outer_induced_svd':prepare_dense(op,y,cert,known_side=known_side,explicit_outer=True)}
    A=induced_dense(op,y,cert,known_side);B=induced_dense(op,y,cert,known_side,explicit_outer=True)
    parity=float(np.max(abs(A-B)));assert np.allclose(A,B,atol=1e-11,rtol=1e-11)
    return out,{'matrix_parity_max_abs':parity,'matrix_shape':A.shape,'matrix_sha256':sha(A),'matrix_bytes':A.nbytes,
                'prepare':{k:{'status':v.status,'diagnostics':v.diagnostics}for k,v in out.items()}}


def eval_model(acq,x,z,eps,max_bound,truth_in_domain=True,reps=3):
    if acq.model is None:return {'status':'acquisition_refused:'+acq.status}
    times=[];result=None
    for _ in range(reps):
        start=perf_counter();r=acq.model.recover(z,noise_bound=eps,max_error_bound=max_bound);times.append((perf_counter()-start)*1e6)
        if result is not None and r.value is not None and result.value is not None:assert r.value.tobytes()==result.value.tobytes()
        result=r
    rec={'status':r.status,'residual':r.residual_norm,'error_bound':r.error_bound,'coefficient_norm':r.coefficient_norm,'numerical_slack':r.numerical_slack,'inferred_support':r.support,'timing_us':times,'median_us':float(np.median(times)),'payload_bytes':acq.model.payload_bytes}
    if r.value is not None:
        err=float(np.linalg.norm(r.value-x));rec.update(error_abs=err,error_rel=err/max(float(np.linalg.norm(x)),1e-300)if np.linalg.norm(x)>0 else None,error_bound_covers_truth=err<=r.error_bound+1e-11 if truth_in_domain else None,exact_support=tuple(np.flatnonzero(abs(x)>1e-12))==tuple(np.flatnonzero(abs(r.value)>1e-12)),value_sha256=sha(r.value))
        if truth_in_domain:assert rec['error_bound_covers_truth']
    return rec


def outer_oracle(x,y):
    if np.linalg.norm(y)==0:return {'status':'known_zero_refused','outer_bytes':8*x.size*y.size}
    # Separate larger information observation, not available to the sketch solvers.
    O=np.outer(x,y);est=O@y/(y@y)
    return {'status':'uncompressed_clean_information_reference','error_abs':float(np.linalg.norm(est-x)),'outer_bytes':O.nbytes}


def op_receipt(op):return {'left_hash':op.left_hash.tolist(),'right_hash':op.right_hash.tolist(),'left_sign':op.left_sign.tolist(),'right_sign':op.right_sign.tolist(),'width':op.width}

def cert_receipt(c):
    if isinstance(c,CoordinateCertificate):return {'kind':c.kind,'source_tag':c.source_tag,'indices':c.indices,'fingerprint':c.fingerprint}
    return {'kind':c.kind,'source_tag':c.source_tag,'basis':packed(c.basis),'fingerprint':c.fingerprint}


def support_condition(rng,seed,p,q,m,k):
    op=TensorSketch.create(p,q,m,int(rng.integers(2**30)));ix=tuple(sorted(map(int,rng.choice(p,k,replace=False))));y=unit(rng.normal(size=q));c=CoordinateCertificate(p,ix,'external support generated before held coefficients')
    models,d=acquire_all(op,y,c);rows=[]
    for _ in range(SAMPLES):
        x=c.expand(unit(rng.normal(size=k)));clean=op.bind(x,y,'outer')
        for noise in NOISE:
            eps=noise*float(np.linalg.norm(clean));w=unit(rng.normal(size=m))*eps;z=clean+w
            rows.append({'noise_fraction':noise,'noise_bound':eps,'x_sha256':sha(x),'z_sha256':sha(z),'x':x.tolist(),'z':z.tolist(),'results':{name:eval_model(a,x,z,eps,.30)for name,a in models.items()},'outer_clean':outer_oracle(x,y)})
    return {'family':'support','p':p,'q':q,'m':m,'rank':k,'known':y.tolist(),'op':op_receipt(op),'certificate':cert_receipt(c),'fit':d,'rows':rows}


def subspace_condition(rng,seed,p,q,m,r):
    op=TensorSketch.create(p,q,m,int(rng.integers(2**30)));truth=np.linalg.qr(rng.normal(size=(p,r)),mode='reduced')[0];fit=rng.normal(size=(4*r,p)) # distinct synthetic observations built from latent subspace below
    coeff=rng.normal(size=(4*r,r));fit=coeff@truth.T;_,_,vh=np.linalg.svd(fit,full_matrices=False);u=vh[:r].T
    c=SubspaceCertificate(u,'independent FIT vectors '+sha(fit),'fit_subspace');y=unit(rng.normal(size=q));models,d=acquire_all(op,y,c);rows=[]
    for _ in range(SAMPLES):
        x=truth@unit(rng.normal(size=r));clean=op.bind(x,y,'outer');assert np.linalg.norm(x-u@(u.T@x))<1e-10
        for noise in NOISE:
            eps=noise*float(np.linalg.norm(clean));z=clean+unit(rng.normal(size=m))*eps
            rows.append({'noise_fraction':noise,'noise_bound':eps,'x_sha256':sha(x),'z_sha256':sha(z),'x':x.tolist(),'z':z.tolist(),'results':{name:eval_model(a,x,z,eps,.30)for name,a in models.items()},'outer_clean':outer_oracle(x,y)})
    # Incompatible source, separate conditional counterexample. A low
    # residual cannot establish the truth of an externally declared domain.
    wrong=rng.normal(size=p);wrong=unit(wrong-u@(u.T@wrong));z=op.bind(wrong,y,'outer')
    outside={'x':wrong.tolist(),'z':z.tolist(),'projection_error':float(np.linalg.norm(wrong-u@(u.T@wrong))),'results':{k:eval_model(a,wrong,z,0.,.30,False)for k,a in models.items()}}
    return {'family':'fit_subspace','p':p,'q':q,'m':m,'rank':r,'known':y.tolist(),'op':op_receipt(op),'fit_source':packed(fit),'certificate':cert_receipt(c),'fit':d,'rows':rows,'outside_domain':outside}


def dense_sparse(A,z,k,eps,bound_cap):
    n=A.shape[1];norms=np.linalg.norm(A,axis=0);top=float(np.max(norms));bottom=float(np.min(norms));margin=128*np.finfo(float).eps*max(A.shape)
    if bottom<=1e-10:return {'status':'dense_zero_column_refused'}
    V=A/norms;G=np.abs(V.T@V);np.fill_diagonal(G,0.);mu=float(np.max(G))+margin;s=min(2*k,n)
    lo=bottom*np.sqrt(max(0.,1-(s-1)*mu-margin));hi=top*np.sqrt(1+(s-1)*mu+margin)
    if lo<=1e-10 or lo<=hi/1000:return {'status':'dense_uniform_refused','coherence_upper':mu}
    start=perf_counter();r=z.copy();selected=[];x=np.zeros(n)
    for _ in range(k):
        if np.linalg.norm(r)<=eps+128*np.finfo(float).eps*max(A.shape)*max(float(np.linalg.norm(z)),1e-300):break
        score=np.abs(V.T@r);score[selected]=-np.inf;i=int(np.argmax(score));selected.append(i)
        coeff=np.linalg.lstsq(A[:,selected],z,rcond=None)[0];x[:]=0;x[selected]=coeff;r=z-A@x
    rnorm=float(np.linalg.norm(r));slack=128*np.finfo(float).eps*max(A.shape)*(np.linalg.norm(z)+hi*np.linalg.norm(x)+np.finfo(float).tiny);bound=(rnorm+eps+slack)/lo
    rec={'status':'conditional_recovered'if rnorm<=eps+slack and bound<=bound_cap else ('residual_refused'if rnorm>eps+slack else 'uncertainty_refused'),'coherence_upper':mu,'residual':rnorm,'error_bound':float(bound),'median_us':(perf_counter()-start)*1e6,'support':tuple(map(int,np.flatnonzero(x))), 'value':x.tolist()}
    return rec


def sparse_condition(rng,seed,m,k,law):
    if law=='zero_dc':
        p=q=m;y=rng.normal(size=m);y-=y.mean();y=unit(y);op=TensorSketch(rng.permutation(m),np.arange(m),rng.choice([-1,1],p),np.ones(q),m)
    elif law=='wo_collision_delta':
        p=m//2;q=4;y=np.array([1.,0.,0.,0.]);op=TensorSketch(rng.choice(m,p,replace=False),np.arange(q),rng.choice([-1,1],p),np.ones(q),m)
    else:
        p=2*m;q=8;y=unit(rng.normal(size=q));op=TensorSketch.create(p,q,m,int(rng.integers(2**30)))
    a=prepare_unknown_sparse(op,y,k);full=CoordinateCertificate.full(p);dense_full=prepare_dense(op,y,full);A=induced_dense(op,y,full,explicit_outer=True);rows=[]
    for _ in range(SAMPLES):
        x=np.zeros(p);x[rng.choice(p,k,replace=False)]=unit(rng.normal(size=k));clean=op.bind(x,y,'outer')
        for noise in NOISE:
            eps=noise*float(np.linalg.norm(clean));z=clean+unit(rng.normal(size=m))*eps
            u=eval_model(a,x,z,eps,.30);d=dense_sparse(A,z,k,eps,.30)
            if 'value'in d:
                value=np.asarray(d.pop('value'));err=float(np.linalg.norm(value-x));d['error_abs']=err
                if d['status']=='conditional_recovered':assert err<=d['error_bound']+1e-11
            rows.append({'noise_fraction':noise,'noise_bound':eps,'x':x.tolist(),'z':z.tolist(),'unknown_sparse':u,'dense_omp':d,'full_dense':eval_model(dense_full,x,z,eps,.30),'outer_clean':outer_oracle(x,y)})
    return {'family':'unknown_sparse','law':law,'p':p,'q':q,'m':m,'max_support':k,'known':y.tolist(),'op':op_receipt(op),'structured':{'status':a.status,'diagnostics':a.diagnostics},'dense_full':{'status':dense_full.status,'diagnostics':dense_full.diagnostics},'rows':rows}


def composed(rng,seed,k):
    p=24;m=16;outdim=8;op1=TensorSketch.create(p,8,m,int(rng.integers(2**30)));op2=TensorSketch.create(m,8,outdim,int(rng.integers(2**30)));y1=unit(rng.normal(size=8));y2=unit(rng.normal(size=8));c1=CoordinateCertificate(p,tuple(sorted(map(int,rng.choice(p,k,replace=False)))),'externally declared initial support');a=prepare_conditional(op1,y1,c1);rec={'rank':k,'op1':op_receipt(op1),'op2':op_receipt(op2),'known1':y1.tolist(),'known2':y2.tolist(),'first_certificate':cert_receipt(c1),'first_status':a.status}
    if a.model is None:return rec
    A=induced_dense(op1,y1,c1);c2=SubspaceCertificate(np.linalg.qr(A,mode='reduced')[0],'derived solely from known first operator+factor+certificate','derived_range');b=prepare_conditional(op2,y2,c2);rec.update(second_status=b.status,second_certificate=cert_receipt(c2))
    if b.model is None:return rec
    rows=[]
    for _ in range(SAMPLES):
        x=c1.expand(unit(rng.normal(size=k)));z=op1.bind(x,y1);w=op2.bind(z,y2)
        for sig in (0.,.01):
            eps=sig*float(np.linalg.norm(w));obs=w+unit(rng.normal(size=outdim))*eps;r2=b.model.recover(obs,noise_bound=eps,max_error_bound=.30);r1=a.model.recover(r2.value,noise_bound=r2.error_bound,max_error_bound=.30)if r2.value is not None else None
            err=float(np.linalg.norm(r1.value-x))if r1 is not None and r1.value is not None else None
            if err is not None:assert err<=r1.error_bound+1e-11
            rows.append({'x':x.tolist(),'z':z.tolist(),'obs':obs.tolist(),'noise_bound':eps,'stage2_status':r2.status,'stage2_bound':r2.error_bound,'stage1_status':r1.status if r1 else 'skipped','stage1_bound':r1.error_bound if r1 else None,'error':err})
    rec['rows']=rows;return rec


def synthetic(seed):
    rng=np.random.default_rng(seed);rows=[]
    for p,q in ((24,16),(64,24)):
        for m in (16,32,64,256):
            for k in (1,4,8,16):rows.append(support_condition(rng,seed,p,q,m,k))
    for m in (8,16,32,64):
        for r in (2,4,8):rows.append(subspace_condition(rng,seed,64,24,m,r))
    for law in ('zero_dc','wo_collision_delta','collision'):
        for m in (32,64):
            for k in (1,2,4):rows.append(sparse_condition(rng,seed,m,k,law))
    return {'seed':seed,'conditions':rows,'composed':[composed(rng,seed,k)for k in (2,3,4,5)]}


def actual_c(archive):
    raw=archive.read_bytes();data=json.loads(lzma.decompress(raw));owners=[]
    for owner in data['owners']:
        fs={}
        for s in owner['sequences']:
            f=KnowledgeFrame(s['frame_h']);assert all(f.identity==v['frame_identity']for v in s['analysis']['cases']);fs.setdefault(f.identity,f)
        owners.append((owner,list(fs.values())))
    fit=np.stack([f.fields()['object']for f in owners[0][1]]);_,_,vh=np.linalg.svd(fit,full_matrices=False);u=vh[:4].T;c=SubspaceCertificate(u,'prior actual C owner '+str(owners[0][0]['seed'])+' FIT sha '+sha(fit),'fit_subspace');rows=[]
    for owner,frames in owners[1:]:
        for f in frames:
            x=f.fields()['object'];y=f.fields()['relation'];xp=u@(u.T@x);projection_error=float(np.linalg.norm(x-xp));r={'seed':owner['seed'],'frame_identity':f.identity,'x':x.tolist(),'known':y.tolist(),'projected_x':xp.tolist(),'projection_error_abs':projection_error,'projection_relative_error':relative_error_local(x,xp),'conditions':[]}
            for m in (16,32,64,128,256,512):
                for hs in (13981,13987):
                    op=TensorSketch.create(len(x),len(y),m,hs+m);z=op.bind(x,y,'outer');zp=op.bind(xp,y,'outer')
                    for cert,domain,truth,obs,inside in ((CoordinateCertificate.full(len(x)),'raw_unrestricted',x,z,True),(c,'raw_FIT_subspace',x,z,False),(c,'detached_projected_subspace',xp,zp,True)):
                        model,d=acquire_all(op,y,cert);r['conditions'].append({'width':m,'hash_seed':hs+m,'domain':domain,'observation_sha':sha(obs),'fit':d,'results':{k:eval_model(a,truth,obs,0.,.10,inside,reps=1)for k,a in model.items()}})
            r['outer_clean']=outer_oracle(x,y);rows.append(r)
    # Independent within-owner object-vector split prevents repeated C object
    # fields from appearing across FIT/HELD even if whole frames differ.
    within=[]
    for owner,frames in owners:
        unique={}
        for f in frames:unique.setdefault(sha(f.fields()['object']),f)
        ids=sorted(unique);fit_rows=np.stack([unique[k].fields()['object']for k in ids[:2]]);_,_,vh2=np.linalg.svd(fit_rows,full_matrices=False)
        cert2=SubspaceCertificate(vh2[:2].T,'same-owner disjoint observed object SHA split '+sha(fit_rows),'fit_subspace')
        for key in ids[2:]:
            fr=unique[key];x=fr.fields()['object'];y=fr.fields()['relation'];xp=cert2.basis@(cert2.basis.T@x);rec={'owner':owner['seed'],'fit_object_sha':ids[:2],'held_object_sha':key,'held_frame_identity':fr.identity,'fit_source':packed(fit_rows),'fit_certificate':cert_receipt(cert2),'projection_relative_error':relative_error_local(x,xp),'conditions':[]}
            assert key not in ids[:2]
            for m in (64,128):
                for hs in (13981,13987):
                    op=TensorSketch.create(len(x),len(y),m,hs+m);models,d=acquire_all(op,y,cert2)
                    rec['conditions'].append({'width':m,'hash_seed':hs+m,'fit':d,'raw':{k:eval_model(a,x,op.bind(x,y),0.,.10,False,reps=1)for k,a in models.items()},'projected':{k:eval_model(a,xp,op.bind(xp,y),0.,.10,True,reps=1)for k,a in models.items()}})
            within.append(rec)
    return {'scope':'actual archived C h, reconstructed pure compressed observations; no physical ticks','archive_sha256':sha256(raw).hexdigest(),'fit_owner':owners[0][0]['seed'],'fit_source':packed(fit),'fit_unique_object_vectors':len({sha(x)for x in fit}),'fit_certificate':cert_receipt(c),'held_owners':[o['seed']for o,_ in owners[1:]],'held_unique_object_vectors':len({sha(np.asarray(r['x']))for r in rows}),'records':rows,'within_owner_object_disjoint':within}


def scale_panel(seed):
    rng=np.random.default_rng(seed);rows=[];p,q=128,64
    for m in (512,1024,2048):
        for family,r,cap in (('support',16,32768),('support',32,32768),('subspace',8,65536),('subspace',16,65536)):
            y=unit(rng.normal(size=q));op=TensorSketch.create(p,q,m,int(rng.integers(2**30)))
            if family=='support':
                # Explicit hash-distinct registered support geometry, chosen
                # independently of held coefficient observations, not a
                # target-conditioned hash choice in execution.
                ix=tuple(sorted(map(int,rng.choice(p,r,replace=False))));h=op.left_hash.copy();h[list(ix)]=rng.choice(m,r,replace=False)
                op=TensorSketch(h,op.right_hash,op.left_sign,op.right_sign,m);cert=CoordinateCertificate(p,ix,'declared hash-distinct support layout')
            else:cert=SubspaceCertificate(np.linalg.qr(rng.normal(size=(p,r)),mode='reduced')[0],'declared independent dense subspace')
            a=prepare_conditional(op,y,cert,caps=RecoveryCaps(max_payload_bytes=cap));b=prepare_dense(op,y,cert,max_payload_bytes=cap);relaxed=prepare_dense(op,y,cert)
            row={'family':family,'width':m,'rank':r,'declared_model_payload_cap':cap,'structured':{'status':a.status,'diagnostics':a.diagnostics},'dense_same_cap':{'status':b.status,'diagnostics':b.diagnostics},'dense_relaxed':{'status':relaxed.status,'diagnostics':relaxed.diagnostics},'op':op_receipt(op),'known_sha256':sha(y),'certificate_sha256':cert.fingerprint,'reads':[]}
            for i in range(12):
                x=cert.expand(unit(rng.normal(size=r)));z=op.bind(x,y,'outer');eps=.01*np.linalg.norm(z);obs=z+unit(rng.normal(size=m))*eps
                row['reads'].append({'x_sha256':sha(x),'obs_sha256':sha(obs),'structured':eval_model(a,x,obs,eps,.30),'dense_relaxed':eval_model(relaxed,x,obs,eps,.30)})
            rows.append(row)
    return {'seed':seed,'conditions':rows}


def relative_error_local(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-300))


def unpack(v):
    a=np.frombuffer(base64.b64decode(v['data']),dtype=np.dtype(v['dtype'])).reshape(v['shape']);assert sha(a)==v['sha256'];return a


def actual_binary(folder):
    rows=[];archives={}
    for seed in (13721,13723):
        p=folder/f'native_event_bridge_evidence_{seed}.json.xz';raw=p.read_bytes();data=json.loads(lzma.decompress(raw));archives[p.name]=sha256(raw).hexdigest();op=TensorSketch.create(128,128,512,seed+310)
        for rec in data['records']['0:dense_copy']['rows']:
            arr=unpack(rec['physical']['spikes']);z=unpack(rec['sidecar']);assert arr.shape==(2,1,128)and np.all((arr==0)|(arr==1));x=arr[0,0].astype(float);y=arr[1,0].astype(float);assert np.array_equal(op.bind(x,y,'outer'),z)
            full=CoordinateCertificate.full(128);acq,fit=acquire_all(op,y,full);r={'seed':seed,'record':rec['i'],'clock_before':rec['clock_before'],'clock_after':rec['clock_after'],'physical_source':rec['physical']['spikes'],'compressed_observation':rec['sidecar'],'left_active':int(np.count_nonzero(x)),'right_active':int(np.count_nonzero(y)),'unrestricted':{'fit':fit,'results':{k:eval_model(a,x,z,0.,.10,reps=1)for k,a in acq.items()}},'outer_clean':outer_oracle(x,y)}
            if np.count_nonzero(x):
                # Explicit ORACLE support baseline. No support is discovered
                # by this from compressed measurement. Empty support is not
                # used as a trivial answer to inflate recovery rate.
                c=CoordinateCertificate(128,tuple(map(int,np.flatnonzero(x))),'external oracle support from held physical capture; conditional only');a,d=acquire_all(op,y,c);r['oracle_support']={'fit':d,'results':{k:eval_model(v,x,z,0.,.10,reps=1)for k,v in a.items()}}
            else:r['oracle_support']={'status':'empty_support_not_counted'}
            u=prepare_unknown_sparse(op,y,4);r['unknown_k4']={'prior_applies_ex_post':np.count_nonzero(x)<=4,'fit':{'status':u.status,'diagnostics':u.diagnostics},'result':eval_model(u,x,z,0.,.10,truth_in_domain=np.count_nonzero(x)<=4,reps=1)};rows.append(r)
    return {'scope':'actual serialized physical events and existing recorded compressed sidecar; no new native ticks','archives_sha256':archives,'records':rows}


def save(path,data):path.write_bytes(lzma.compress((json.dumps(data,allow_nan=False,separators=(',',':'),default=lambda x:x.item()if isinstance(x,np.generic)else str(x))+'\n').encode()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--folder',type=Path,required=True);p.add_argument('--actual',action='store_true');p.add_argument('--synthetic',action='store_true');p.add_argument('--scale',action='store_true');a=p.parse_args()
    if not(a.actual or a.synthetic or a.scale):p.error('select actual/synthetic/scale')
    if a.scale:
        save(a.folder/'conditional_unbinding_evidence_scale.json.xz',{'records':[scale_panel(s)for s in a.seeds]});print('scale done',flush=True)
    if a.synthetic:
        for seed in a.seeds:save(a.folder/f'conditional_unbinding_evidence_{seed}.json.xz',synthetic(seed));print('synthetic',seed,flush=True)
    if a.actual:
        save(a.folder/'conditional_unbinding_evidence_actual_c.json.xz',actual_c(a.folder/'query_session_evidence.json.xz'));print('actual C done',flush=True)
        save(a.folder/'conditional_unbinding_evidence_actual_binary.json.xz',actual_binary(a.folder));print('actual binary done',flush=True)
if __name__=='__main__':main()
