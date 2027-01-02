"""Actual observed phone/watch phase residual calibration, actor grouped."""
import argparse,json,math,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..goa_orange.phase_alignment import fit_orientation,fit_complex_diagonal

CACHE_SHA='e576fbf211d496a4b448a5f45d11b8cc8771fef955be8e410196415c5b48c316'
OUTER_SHA='6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469'
INNER_SHA='1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695'
SEEDS=(26901,26903,26907,26909,26911,26913)
LAMS=(.001,.01,.1,1.)

def filehash(p):return sha256(p.read_bytes()).hexdigest()
def weight(g):
    w=np.array([1/np.count_nonzero(g==i)for i in g]);return w/w.sum()
def standard(x,w):
    m=w@x;s=np.sqrt(w@(x-m)**2);return m,np.maximum(s,1e-8)
def endpoint_hash(u,a,v,x):return sha256(json.dumps((int(u),str(a),v),separators=(',',':')).encode()+np.asarray(x,dtype='<f8').tobytes()).hexdigest()
def prepare(cache,out,seeds=SEEDS):
    raw=cache.read_bytes();assert sha256(raw.rstrip(b'\n')).hexdigest()==CACHE_SHA
    source=json.loads(raw);assert source['outer_sha']==OUTER_SHA and source['inner_sha']==INNER_SHA
    rows=source['rows'];actors=sorted({x['person']for x in rows});acts=sorted({x['activity']for x in rows});out.mkdir(parents=True,exist_ok=True)
    cases=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);g=rng.permutation(actors);a=rng.permutation(acts)
        split={k:tuple(map(int,v))for k,v in zip(('fit','sel','cal','held'),(g[:24],g[24:30],g[30:40],g[40:]))}
        known=tuple(map(str,a[:12]))
        for source,target in (('phone','watch'),('watch','phone')):
            stem=f'{seed}-{source}';src={};manifest=dict(seed=seed,source=source,target=target,groups=split,known=known)
            for name,group in split.items():
                rr=sorted([v for v in rows if v['person']in group and (name=='held'or v['activity']in known)],key=lambda x:(x['person'],x['activity']))
                X=np.asarray([np.mean(v[source+'_invariant'],axis=0)for v in rr]);Y=np.asarray([np.mean(v[target+'_invariant'],axis=0)for v in rr])
                gg=np.asarray([v['person']for v in rr]);aa=np.asarray([v['activity']for v in rr]);ids=np.asarray([f'{u}:{a}'for u,a in zip(gg,aa)])
                src.update({name+'_x':X,name+'_g':gg,name+'_a':aa,name+'_ids':ids,name+'_pins':np.asarray([endpoint_hash(u,a,source,x)for u,a,x in zip(gg,aa,X)])})
                p=out/(stem+'-'+name+'-target.npz');np.savez(p,y=Y,ids=ids,pins=np.asarray([endpoint_hash(u,a,target,y)for u,a,y in zip(gg,aa,Y)]))
                manifest.update({name+'_target':p.name,name+'_sha':filehash(p)})
            p=out/(stem+'-src.npz');np.savez(p,**src);manifest.update(source_file=p.name,source_sha=filehash(p));cases.append(manifest)
    (out/'manifest.json').write_text(json.dumps(dict(cache_sha=CACHE_SHA,outer_sha=OUTER_SHA,inner_sha=INNER_SHA,cases=cases),indent=2,sort_keys=True))

def turns(x,A):return np.remainder(x@A.T,1.)
def unit(t):return np.exp(2j*np.pi*t)
def error(center,target):return np.abs(np.remainder(center-target+.5,1.)-.5)
def phase_from_complex(z):
    return np.remainder(np.angle(z)/(2*np.pi),1.),np.abs(z)<=1e-10
def ridge(X,Y,g,fraction):
    w=weight(g);mx=w@X;my=w@Y;x=X-mx;y=Y-my;G=x.T@(w[:,None]*x)
    lam=fraction*max(float(np.trace(G)/len(G)),1e-8)
    return np.linalg.solve(G+lam*np.eye(len(G)),x.T@(w[:,None]*y)),mx,my
def lowrank(W,r):
    u,s,v=np.linalg.svd(W,full_matrices=False);return (u[:,:r]*s[:r])@v[:r]
def rank_quantile(scores,g):
    gs=np.array([np.max(scores[g==i])for i in sorted(set(g))])
    k=((len(gs)+1)*9+9)//10
    return (None if k>len(gs) else float(np.sort(gs)[k-1])),len(gs),k
def radii_from(q,scale,N,invalid):
    r=np.broadcast_to(.5 if q is None else np.minimum(.5,q*scale),(N,len(scale))).copy()
    r[invalid]=.5
    return r
def metrics(err,r,g):
    good=(err<=r+1e-12).all(1);return dict(rows=len(good),groups=len(set(g)),row_covered=int(good.sum()),actor_covered=sum(bool(good[g==i].all())for i in set(g)),
        mean_radius=float(np.mean(r)),informative_rows=int((r<.5).all(1).sum()),informative_planes=int((r<.5).sum()),
        material_rows=int((r<=.25).all(1).sum()),material_planes=int((r<=.25).sum()),plane_count=r.size)
def run_case(root,meta,planes):
    p=root/meta['source_file'];assert filehash(p)==meta['source_sha']
    with np.load(p,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for split in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[split+'_pins'],S[split+'_g'],S[split+'_a'],S[split+'_x']))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(split):
        p=root/meta[split+'_target'];assert filehash(p)==meta[split+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[split+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[split+'_g'],S[split+'_a'],y,strict=True));return y
    g=S['fit_g'];X=S['fit_x'];Y=target('fit');w=weight(g);xm,xs=standard(X,w);ym,ys=standard(Y,w)
    X=(X-xm)/xs;Y=(Y-ym)/ys
    Z={k:(S[k+'_x']-xm)/xs for k in ('fit','sel','cal','held')}
    rng=np.random.default_rng(meta['seed']+planes+(0 if meta['source']=='phone'else 100000))
    A=rng.normal(size=(planes,X.shape[1]))*.5/np.sqrt(X.shape[1])
    TX={k:turns(z,A)for k,z in Z.items()};TY=turns(Y,A);zx,zy=unit(TX['fit']),unit(TY)
    Ysel=turns((target('sel')-ym)/ys,A)
    degree=min(X.shape[1],Y.shape[1])
    arms={};diag=fit_complex_diagonal(zx,zy,g);rot=fit_orientation(zx,zy,g,permute=False);prom=fit_orientation(zx,zy,g,permute=True)
    arms['identity']=(lambda k:(TX[k],np.zeros_like(TX[k],dtype=bool)),0)
    arms['rotor']=(lambda k:phase_from_complex(rot.apply(unit(TX[k]))),rot.parameter_bytes)
    arms['perm_rotor']=(lambda k:phase_from_complex(prom.apply(unit(TX[k]))),prom.parameter_bytes)
    arms['complex_linear']=(lambda k:phase_from_complex(unit(TX[k])*diag[0]),planes*16)
    max_bytes=prom.parameter_bytes
    max_rank=min(degree,max(1,(max_bytes//8-Y.shape[1])//(X.shape[1]+Y.shape[1])))
    def raw_arm(rank):
        options=[]
        for lam in LAMS:
            W,xx,yy=ridge(X,Y,g,lam)
            if rank<degree:W=lowrank(W,rank)
            pred=turns((Z['sel']-xx)@W+yy,A);e=error(pred,Ysel)
            score=float(weight(S['sel_g'])@np.mean(e**2,axis=1));options.append((score,lam,W,xx,yy))
        _,lam,W,xx,yy=min(options,key=lambda z:(z[0],z[1]))
        # Centering folded into affine bias in deployment.
        bias=yy-xx@W
        size=8*(Y.shape[1]+(W.size if rank==degree else rank*(X.shape[1]+Y.shape[1])))
        return (lambda k:(turns(Z[k]@W+bias,A),np.zeros_like(TX[k],dtype=bool)),size),lam
    arms['raw_rank'],rank_lam=raw_arm(max_rank);arms['raw_full'],full_lam=raw_arm(degree)
    assert arms['raw_rank'][1]<=max_bytes
    predictions={};h=sha256();times={}
    for name,(predict,size)in arms.items():
        t=time.perf_counter();predictions[name]={k:predict(k)for k in ('fit','sel','cal','held')};times[name]=(time.perf_counter()-t)*1000
        for k in ('cal','held'):
            z,invalid=predictions[name][k];h.update(z.tobytes());h.update(invalid.tobytes())
    commitment=h.hexdigest()
    # Predictions computed and committed before residual and HELD target audit.
    Ycal=turns((target('cal')-ym)/ys,A);Yheld=turns((target('held')-ym)/ys,A);known=np.isin(S['held_a'],meta['known']);results=[]
    for name,(predict,size)in arms.items():
        f,finv=predictions[name]['fit'];sel,sinv=predictions[name]['sel'];c,cinv=predictions[name]['cal'];hh,hinv=predictions[name]['held']
        ef=error(f,TY);ec=error(c,Ycal);eh=error(hh,Yheld);ec[cinv]=.5
        raw_scale=np.maximum(np.median(ef,axis=0),.005);raw_scale=np.clip(raw_scale/max(float(np.median(raw_scale)),.005),.25,4.)
        for policy in ('actor_uniform','actor_scaled','context_uniform'):
            scale=raw_scale if policy=='actor_scaled'else np.ones(planes);g=S['cal_g'];a=S['cal_a'];raw={}
            if policy=='context_uniform':
                rr=np.full_like(eh,.5)
                for ctx in meta['known']:
                    m=a==ctx;hmask=S['held_a']==ctx
                    q,n,k=rank_quantile((ec[m]/scale).max(1),g[m]);raw[ctx]=(q,n,k)
                    rr[hmask]=radii_from(q,scale,int(hmask.sum()),hinv[hmask])
            else:
                q,n,k=rank_quantile((ec/scale).max(1),g);raw['all']=(q,n,k);rr=radii_from(q,scale,len(eh),hinv)
            for scope,mask in (('known',known),('unseen',~known)):
                mm=metrics(eh[mask],rr[mask],S['held_g'][mask]);results.append(dict(arm=name,policy=policy,scope=scope,metrics=mm,calibration=raw,
                    model_bytes=size,encoding_bytes=A.nbytes+sum(v.nbytes for v in (xm,xs,ym,ys)),scale_bytes=raw_scale.nbytes if policy=='actor_scaled'else 0,
                    residual_metadata_bytes=len(raw)*24,mean_unbounded_error=float(np.mean(eh[mask])),invalid_planes=int(hinv[mask].sum()),prediction_ms=times[name]))
    return dict(seed=meta['seed'],source=meta['source'],planes=planes,rank_budget=max_rank,rank_lambda=rank_lam,full_lambda=full_lam,prediction_sha=commitment,results=results)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cache',type=Path);a.add_argument('--shards',type=Path,required=True);args=a.parse_args()
    if args.cache:prepare(args.cache,args.shards)
    manifest=json.loads((args.shards/'manifest.json').read_text());rows=[]
    for meta in manifest['cases']:
        for planes in (32,128):rows.append(run_case(args.shards,meta,planes))
    print(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
