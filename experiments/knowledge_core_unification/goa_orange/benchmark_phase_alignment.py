"""Fresh actor/action held physical descriptors; induced phase charts not HKB facts."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from . import benchmark_triangle_transport as prep
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .phase_alignment import fit_orientation,fit_complex_diagonal,real_planes,complex_planes,centered_complex_error
from .ridge_selection import CHOICES
from .prepare_chain_shards import file_hash

SEEDS={'MHEALTH':(16001,16007,16033,16057,16061,16063),'PAMAP2':(16103,16111,16127,16139,16141,16183)}
WIDTHS=(32,128)
REGIMES=('shared','independent','oriented') # last uses known induced permutation/rotor, not actual physical law

def encoded(x,y,g,cx,hx,cy,hy,seed,P,regime):
    rng=np.random.default_rng(seed);w=weights(g);xm,xs=moments(x,w);ym,ys=moments(y,w)
    A=rng.normal(size=(x.shape[1],P))*.5/np.sqrt(x.shape[1]);B=A.copy() if regime!='independent' else rng.normal(size=A.shape)*.5/np.sqrt(x.shape[1])
    phi=np.zeros(P)
    if regime=='oriented':
        B=B[:,rng.permutation(P)];phi=rng.uniform(-np.pi,np.pi,P)
    def enc(z,m,s,F,b):return np.exp(1j*((z-m)/s@F+b))
    return (enc(x,xm,xs,A,0),enc(y,ym,ys,B,phi),enc(cx,xm,xs,A,0),enc(hx,xm,xs,A,0),
            enc(cy,ym,ys,B,phi),enc(hy,ym,ys,B,phi),A.nbytes+B.nbytes+xm.nbytes+xs.nbytes+ym.nbytes+ys.nbytes+phi.nbytes)

def fit_arms(x,y,g):
    t=perf_counter();w=weights(g);P=x.shape[1];r=real_planes(x);s=real_planes(y)
    models={'identity':(lambda z:z,0),'mean':(lambda z:np.broadcast_to(w@y,z.shape),P*16)}
    for perm in (False,True):
        m=fit_orientation(x,y,g,permute=perm);models['rotor_perm' if perm else 'rotor']=(m.apply,m.parameter_bytes)
    for affine in (False,True):
        a,b=fit_complex_diagonal(x,y,g,affine=affine,ridge=.001)
        models['complex_affine' if affine else 'complex_linear']=(lambda z,a=a,b=b:z*a+b, P*(32 if affine else 16))
    # Strong full real-coordinate controls. Weighted centering, incl translation.
    rm=w@r;sm=w@s;u,_,vh=np.linalg.svd((r-rm).T@(w[:,None]*(s-sm)),full_matrices=False);O=u@vh
    models['orthogonal']=(lambda z:complex_planes((real_planes(z)-rm)@O+sm),O.nbytes+rm.nbytes+sm.nbytes)
    # FIT actor-deleted ridge with fold-specific centering of phase coordinates.
    losses={l:[] for l in CHOICES}
    for G in sorted(set(g)):
        keep=g!=G
        for l in CHOICES:
            a,b=fit_ridge(r[keep],s[keep],g[keep],l);losses[l].append(float(np.mean((r[~keep]@a+b-s[~keep])**2)))
    l=min(CHOICES,key=lambda k:np.mean(losses[k]));a,b=fit_ridge(r,s,g,l)
    models['ridge']=(lambda z:complex_planes(real_planes(z)@a+b),a.nbytes+b.nbytes)
    return models,1000*(perf_counter()-t)

def normalize(z):
    # Strong unit projection control; zero magnitude is explicit refusal.
    a=abs(z);return np.where(a>1e-12,z/np.maximum(a,1e-12),np.nan)

def case(root,m):
    src=root/m['source_path'];assert file_hash(src)==m['source_sha']
    with np.load(src,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def target(name):
        p=root/m[name+'_path'];assert file_hash(p)==m[name+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],s[name+'_id']);return f['y']
    Y=target('fit');C=target('cal');rows=[];predictions=[];g=s['fit_g'];assert not set(g)&set(s['cal_g']) and not set(g)&set(s['held_g']) and not set(s['cal_g'])&set(s['held_g'])
    # HELD target values never opened until all source predictions committed.
    for j in range(2):
      for P in WIDTHS:
       for reg in REGIMES:
        zero=np.empty((0,Y.shape[-1]));seed=m['seed']+m['source']*100003+j*10007+P
        x,y,cx,hx,cy,_,encbytes=encoded(s['fit_x'],Y[:,j],g,s['cal_x'],s['held_x'],C[:,j],zero,seed,P,reg)
        models,ms=fit_arms(x,y,g);base=float(weights(s['cal_g'])@centered_complex_error(np.broadcast_to(weights(g)@y,cy.shape),cy))
        for name,(f,nbytes) in models.items():
            t=perf_counter();cp=f(cx);hp=f(hx);read_ms=1000*(perf_counter()-t)
            for unit in (False,True) if name in ('complex_linear','complex_affine','orthogonal','ridge','mean') else (False,):
                a,b=(normalize(cp),normalize(hp)) if unit else (cp,hp);cal=centered_complex_error(a,cy);eligible=np.isfinite(cal).all() and float(weights(s['cal_g'])@cal)<=.95*base
                predictions.append((j,P,reg,name+('_unit' if unit else ''),b,eligible,float(weights(s['cal_g'])@cal),base,nbytes,encbytes,ms,read_ms))
    digest=sha256()
    for row in predictions:digest.update(row[4].tobytes())
    commit=digest.hexdigest();H=target('held')
    for j,P,reg,name,hp,eligible,cal,base,nbytes,encbytes,ms,read_ms in predictions:
        seed=m['seed']+m['source']*100003+j*10007+P
        *_,hy,_=encoded(s['fit_x'],Y[:,j],g,s['cal_x'],s['held_x'],C[:,j],H[:,j],seed,P,reg)
        e=centered_complex_error(hp,hy);known=np.isin(s['held_act'],m['known'])
        for scope,mask in [('known',known),('held_activity',~known)]:
            v=e[mask];w=weights(s['held_g'][mask]);angular=np.angle(hp[mask]*hy[mask].conj());rows.append(dict(dataset=m['dataset'],seed=m['seed'],source=m['source'],target=m['targets'][j],planes=P,regime=reg,arm=name,scope=scope,rows=int(mask.sum()),rms=float(np.sqrt(w@v)),angle_rms=float(np.sqrt(w@np.mean(angular**2,axis=1))),cal_mse=cal,cal_mean_mse=base,eligible=bool(eligible),parameter_bytes=nbytes,encoding_bytes=encbytes,fit_all_ms=ms,read_ms=read_ms,source_fit_rows=len(g),source_fit_bytes=s['fit_x'].nbytes,source_query_bytes=s['held_x'].nbytes,fit_target_bytes=Y[:,j].nbytes,cal_target_bytes=C[:,j].nbytes,held_audit_bytes=H[:,j].nbytes,execution_permitted=False))
    return dict(dataset=m['dataset'],seed=m['seed'],source=m['source'],prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prep.SEEDS=SEEDS;prep.prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:
        cases.append(case(a.shards,c));print(c['dataset'],c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.phase-alignment.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
