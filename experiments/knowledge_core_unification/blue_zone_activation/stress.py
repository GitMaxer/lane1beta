"""Role cleanup and conflict stress on actual token SDR addresses.
Known dictionary retrieval, not acquisition or endogenous semantic typing."""
import argparse,json
from pathlib import Path
import numpy as np
from ziwago.core.harmonic_microzones import compile_native_tokens,rotate
from .geometry import Geometry,Frame,unit,SLOTS
from .fast import WalshGeometry,fwht
from .benchmark import make_core
from ..blue_wave17_hypergraph.native_candidate import req

def run(core,seed):
    rng=np.random.default_rng(seed+430)
    ids=rng.choice(np.arange(32,50256),size=1024,replace=False).tolist()
    t=compile_native_tokens(core.vsa_encoder,ids,dtype=np.float64)
    v=unit(t.flat)
    # Exact canonical SDR aliases are intrinsic upstream, distinct from
    # collisions of a compressed representation or retrieval failure.
    unique=len({a.tobytes()for a in t.bins})
    tuples=rng.integers(0,len(ids),size=(768,3))
    # Prevent same literal participant inside the tuple.
    for i,k in enumerate(tuples):
        while len(set(k))!=3:k[:]=rng.integers(0,len(ids),size=3)
    noise=rng.normal(size=(len(tuples),64));noise=unit(noise)
    out={}
    for mode,G in [('embedded',Geometry),('external',Geometry),('factor_qr',Geometry),('factor_walsh',WalshGeometry)]:
        g=G(seed+12150);m=mode if mode in ('embedded','external')else 'factorized'
        h=np.stack([g.frame(v[k],m).h for k in tuples])
        if m=='embedded':
            bases=[unit(rotate(v.reshape(-1,8,8),s).reshape(-1,64))for s in g.shifts]
        elif m=='external':bases=[v[:,p]*s for p,s in zip(g.perm,g.sign)]
        elif mode=='factor_qr':bases=[unit(v@p)for p in g.proj]
        else:bases=[np.stack([unit(fwht(x[p]*s)[:d])for x in v])for p,s,d in zip(g.perm,g.sign,SLOTS)]
        scores={}
        for magnitude in (0.,.15,.4,.8):
            x=unit(h+magnitude*noise)
            views=[x]*3 if m!='factorized' else np.split(x,[24,48],axis=1)
            preds=[];ties=[];margins=[]
            for j,(q,b) in enumerate(zip(views,bases)):
                z=unit(q)@b.T;target=tuples[:,j];p=z.argmax(-1)
                # Refuse exact ties even if argmax happened to hit.
                top=np.partition(z,-2,axis=1)[:,-2:]
                tie=np.abs(top[:,1]-top[:,0])<=1e-10
                preds.append((p==target)&~tie);ties.append(tie)
                true=z[np.arange(len(z)),target];z[np.arange(len(z)),target]=-np.inf
                margins.append(true-z.max(-1))
            hit=np.stack(preds,axis=1)
            scores[str(magnitude)]=dict(correct=int(hit.sum()),all_three=int(hit.all(1).sum()),n=int(hit.size),ties=int(np.sum(ties)),margin_median=float(np.median(margins)))
        # Replace one role with a nearby actual code (highest nonidentical
        # token cosine). Preserve other two identities, not labels.
        gram=v@v.T;np.fill_diagonal(gram,-np.inf);near=gram.argmax(1)
        rows=[];protected=0
        for i,k in enumerate(tuples):
            j=i%3;new=k.copy();new[j]=near[k[j]]
            if new[j] in k and new[j]!=k[j]:continue
            f=g.frame(v[new],m).h
            if m=='factorized':
                oldblocks=np.split(h[i],[24,48]);newblocks=np.split(f,[24,48])
                protected+=sum(np.array_equal(oldblocks[z],newblocks[z])for z in range(3)if z!=j)
            rows.append(float(h[i]@f))
        out[mode]=dict(scores=scores,substitution=dict(n=len(rows),cos_median=float(np.median(rows)),cos99=sum(z>.99 for z in rows),exact=sum(z>1-1e-12 for z in rows),protected_slots=protected if m=='factorized' else None),projected_aliases=[len(b)-len({x.tobytes()for x in b})for b in bases])
    return dict(seed=seed,token_count=len(ids),unique_canonical=unique,source_hash=__import__('hashlib').sha256(t.bins.tobytes()).hexdigest(),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[12089,12097,12107]);a=p.parse_args()
    res=[]
    for seed in a.seeds:
        c=make_core(seed,a.assets)
        try:
            res.append(run(c,seed));a.out.write_text(json.dumps(res,allow_nan=False));print(seed,flush=True)
        finally:c.close()
