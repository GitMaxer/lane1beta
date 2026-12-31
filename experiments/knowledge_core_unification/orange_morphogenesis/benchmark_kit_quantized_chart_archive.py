"""M233 actual bounded quantized transport of candidate physical charts,
original source record retained and required for cold qualification.
Compare exact bytes, canonical decoding and low-rank spectral error to
full FP64 check; source-state pin from actual FIT/CAL raw clip digests.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_kit_multichannel_effect_field import records
from .reliable_chart_delta import principal_delta
from .quantized_chart_delta import quantized_candidate
from .compact_chart_archive import pack
from .quantized_chart_archive import pack_candidate,unpack_candidate
from hashlib import sha256

def run(seed,X,Y,B,G,C,pins):
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(G)));n=len(groups)
    sets=[set(z) for z in (groups[:int(.6*n)],groups[int(.6*n):int(.8*n)],groups[int(.8*n):])]
    fi,ca,he=[np.flatnonzero(np.isin(G,list(s))) for s in sets]
    source_pin=sha256("".join(sorted(pins[x] for x in set(C[np.r_[fi,ca]]))).encode()).hexdigest()
    def w(ix):
        _,rev,cnt=np.unique(G[ix],return_inverse=True,return_counts=True);return 1/cnt[rev]
    def loss(p,ix):return float(np.average(np.mean((p-Y[ix])**2,axis=1),weights=w(ix)))
    scale=np.maximum(np.sqrt(np.average(Y[fi]**2,axis=0,weights=w(fi))),.05);Y=Y/scale;B=B[:,1]/scale
    mu=np.average(X[fi],axis=0,weights=w(fi));sd=np.maximum(np.sqrt(np.average((X[fi]-mu)**2,axis=0,weights=w(fi))),.05);A=(X-mu)/sd
    Z=np.column_stack((np.ones(len(X)),A))
    def fit(ix,l):
        wt=w(ix);beta=np.clip(np.sum(wt[:,None]*B[ix]*Y[ix],axis=0)/np.maximum(np.sum(wt[:,None]*B[ix]**2,axis=0),1e-12),0,1.5)
        z=B*beta;r=Y-z;sw=np.sqrt(wt/wt.mean());a=Z[ix]*sw[:,None];W=np.linalg.solve(a.T@a+l*np.eye(a.shape[1]),a.T@(r[ix]*sw[:,None]))
        return z,z+Z@W
    options=[]
    for l in (.1,1.,10.,100.,1000.):
        b,p=fit(fi,l);options.append((loss(p[ca],ca),l,b,p))
    _,l,base,pred=min(options,key=lambda x:(x[0],x[1]))
    fg=list(rng.permutation(sorted(sets[0])));witnessB=np.zeros_like(Y[fi]);witnessP=np.zeros_like(Y[fi])
    for block in np.array_split(fg,4):
        held=np.isin(G[fi],block);b,p=fit(fi[~held],l);witnessB[held]=b[fi[held]];witnessP[held]=p[fi[held]]
    E=Y[fi]-witnessB;F=Y[fi]-witnessP
    def basis(mask):
        e=E[mask];f=F[mask];wt=w(fi[mask]);wt/=wt.sum();D=e.T@(e*wt[:,None])-f.T@(f*wt[:,None]);ev,U=np.linalg.eigh((D+D.T)/2)
        return U[:,-14:]
    global_basis=basis(np.ones(len(fi),bool))
    delta=pred-base
    gp=base+(delta@global_basis)@global_basis.T
    # Actor-balanced unsupervised FIT state PCA; local charts never
    # consider outcome when establishing cluster memberships.
    sw=np.sqrt(w(fi));_,_,vt=np.linalg.svd(A[fi]*sw[:,None],full_matrices=False)
    features=A@vt[:16].T
    # Euclidean clustering on measured physical state, equal actor weight.
    def kmeans(k):
        centers=features[rng.choice(fi,k,replace=False)].copy()
        wt=w(fi)
        for _ in range(25):
            d=np.sum((features[fi,None,:]-centers[None,:,:])**2,axis=2);lab=np.argmin(d,axis=1)
            nxt=centers.copy()
            for j in range(k):
                sel=lab==j
                if sel.any():nxt[j]=np.average(features[fi][sel],axis=0,weights=wt[sel])
            if np.max(abs(nxt-centers))<1e-9:break
            centers=nxt
        ds=np.sum((features[:,None,:]-centers[None,:,:])**2,axis=2)
        return np.argmin(ds,axis=1),ds.min(1)
    results={}
    exact_error=0.;archive_records=0;archive_checks=0;refusals=0;error_delta=0.
    for k in (2,4,8):
        lab,dist=kmeans(k);local=gp.copy();unconditional=gp.copy();compressed=gp.copy();quant8=gp.copy();quant16=gp.copy();enabled=[];detail=[];bytes_=global_basis.size*8;bytes8=global_basis.size*8;bytes16=global_basis.size*8;reduced=0;ok8=0;ok16=0;bound_error=0.;op8=0.;op16=0.;wire8=global_basis.size*8;wire16=global_basis.size*8;wire_exact=global_basis.size*8
        for j in range(k):
            fmask=lab[fi]==j;cc=ca[lab[ca]==j];hh=he[lab[he]==j]
            nfit=len(set(G[fi][fmask]));ncal=len(set(G[cc]))
            if nfit<4 or ncal<3 or fmask.sum()<28:continue
            v=basis(fmask);candidate=base+(delta@v)@v.T
            ii=np.flatnonzero(lab==j);unconditional[ii]=candidate[ii]
            # CAL must improve >1% and a majority actor groups must improve;
            # independent source confidence radius bounded by FIT cluster.
            threshold=float(np.quantile(dist[fi][fmask],.95));valid=cc[dist[cc]<=threshold]
            if len(set(G[valid]))<3:continue
            improved=[loss(candidate[valid[G[valid]==g]],valid[G[valid]==g]) < loss(gp[valid[G[valid]==g]],valid[G[valid]==g]) for g in set(G[valid])]
            accept=loss(candidate[valid],valid)<.99*loss(gp[valid],valid) and sum(improved)>len(improved)/2
            applied=ii[dist[ii]<=threshold]
            info=dict(cluster=j,fit_groups=nfit,cal_groups=ncal,held=len(hh),accepted=bool(accept),cal_global=loss(gp[valid],valid),cal_local=loss(candidate[valid],valid),held_applied=int(np.sum((lab[he]==j)&(dist[he]<=threshold))) if accept else 0)
            if accept:
                local[applied]=candidate[applied];enabled.append(j)
                delta_chart=principal_delta(global_basis,v)
                ref=delta_chart.project(delta[applied],global_basis)
                err=float(np.max(abs(ref-((delta[applied]@v)@v.T)))) if len(applied) else 0.;exact_error=max(exact_error,err);assert err<2e-6
                fullgain=loss(gp[valid],valid)-loss(candidate[valid],valid)
                # Principal planes are mutually orthogonal; their projected
                # loss improvements can rank changes without arbitrary axes.
                old,new=delta_chart.pair(global_basis)
                plane_gains=[]
                for q in range(delta_chart.rank):
                    d=delta[valid]@new[:,q:q+1]@new[:,q:q+1].T-delta[valid]@old[:,q:q+1]@old[:,q:q+1].T
                    plane_gains.append(loss(gp[valid],valid)-loss(gp[valid]+d,valid))
                choices=list(np.argsort(-np.asarray(plane_gains),kind='stable'))
                use=None
                for rank in range(1,len(choices)+1):
                    q=delta_chart.select(choices[:rank]);cost=q.coordinates*8+32
                    if cost>=v.size*8:break
                    trial=base[valid]+q.project(delta[valid],global_basis)
                    groups_valid=set(G[valid]);gimp=[loss(trial[G[valid]==g],valid[G[valid]==g])<loss(gp[valid[G[valid]==g]],valid[G[valid]==g]) for g in groups_valid]
                    retain=(loss(gp[valid],valid)-loss(trial,valid))/fullgain
                    if retain>=.8 and sum(gimp)>len(gimp)/2:
                        use=(q,cost,float(retain));break
                if use is None:
                    compressed[applied]=candidate[applied];quant8[applied]=candidate[applied];quant16[applied]=candidate[applied];bytes_+=v.size*8;bytes8+=v.size*8;bytes16+=v.size*8;wire8+=v.size*8;wire16+=v.size*8;wire_exact+=v.size*8;info.update(compact=False,rank=14,retained_cal_gain=1.)
                else:
                    q,cost,retain=use;exact=q.project(delta[applied],global_basis);compressed[applied]=base[applied]+exact;bytes_+=cost;reduced+=1;info.update(compact=True,rank=q.rank,retained_cal_gain=retain)
                    original=pack(q,source_pin);original_digest=sha256(original).hexdigest();wire_exact+=len(original)
                    for bits,eps,arr in ((8,.02,quant8),(16,.001,quant16)):
                        cand,proof=quantized_candidate(q,global_basis,bits=bits,epsilon=eps)
                        if proof['admitted']:
                            qual=dict(expected_base=global_basis,expected_source_pin=source_pin,expected_exact_digest=original_digest,epsilon=eps)
                            raw,r=pack_candidate(original,bits=bits,**qual);loaded,z=unpack_candidate(raw,original,**qual)
                            assert raw==pack_candidate(original,bits=bits,**qual)[0] and r==z
                            ref=cand.project(delta[applied],global_basis);restored=loaded.project(delta[applied],global_basis);assert np.array_equal(ref,restored)
                            error_delta=max(error_delta,abs(r['operator_error']-proof['operator_error']));assert abs(r['operator_error']-proof['operator_error'])<1e-10
                            archive_records+=1;archive_checks+=len(applied)
                            for bad,orig,pol in ((raw[:-1],original,qual),(raw,b'',qual),(raw,original,dict(qual,expected_source_pin='0'*64))):
                                try:unpack_candidate(bad,orig,**pol)
                                except ValueError:refusals+=1
                                else:raise AssertionError('invalid candidate transport admitted')
                            cand=loaded;wirelen=len(raw)
                        else:wirelen=len(original)
                        if bits==8:wire8+=wirelen
                        else:wire16+=wirelen
                        projected=cand.project(delta[applied],global_basis)
                        err=np.linalg.norm(projected-exact,axis=1)-proof['operator_error']*np.linalg.norm(delta[applied],axis=1)
                        if len(err):bound_error=max(bound_error,float(np.max(err)));assert np.max(err)<=1e-10
                        arr[applied]=base[applied]+projected; info[f'quant{bits}']=proof
                        nbyte=proof['logical_bytes']+32 if proof['admitted'] else cost
                        if bits==8:bytes8+=nbyte;ok8+=int(proof['admitted']);op8=max(op8,proof['operator_error'])
                        else:bytes16+=nbyte;ok16+=int(proof['admitted']);op16=max(op16,proof['operator_error'])
            detail.append(info)
        results[str(k)]=dict(cal_mse=loss(local[ca],ca),held_mse=loss(local[he],he),unconditional_held=loss(unconditional[he],he),enabled=enabled,stored_basis_coords=(1+len(enabled))*14*47,active_rank=14,compact_cal_mse=loss(compressed[ca],ca),compact_held_mse=loss(compressed[he],he),compact_bytes=bytes_,dense_bytes=(1+len(enabled))*14*47*8,compacted_charts=reduced,quant8_held=loss(quant8[he],he),quant16_held=loss(quant16[he],he),quant8_bytes=bytes8,quant16_bytes=bytes16,admitted8=ok8,admitted16=ok16,operator8_max=op8,operator16_max=op16,bound_excess_max=bound_error,exact_wire=wire_exact,quant8_wire=wire8,quant16_wire=wire16,detail=detail)
    best=min(results,key=lambda k:(results[k]['cal_mse'],results[k]['stored_basis_coords']))
    return dict(seed=seed,lambda_=l,base_held=loss(base[he],he),global_rank14=loss(gp[he],he),global_cal=loss(gp[ca],ca),full=loss(pred[he],he),selected=best,full_projector_max_error=exact_error,archive_records=archive_records,archive_checks=archive_checks,refusals=refusals,lowrank_vs_full_error=error_delta,arms=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);X,Y,B,G,C=records(rs);panels=[];pins={r["id"]:r["pin"] for r in rs}
    for seed in range(217101,217152,10):
        r=run(seed,X,Y,B,G,C,pins);panels.append(r);print(seed,r['global_rank14'],r['selected'],r['arms'][r['selected']],flush=True)
    a.out.write_text(json.dumps(dict(scope='INT8/INT16 candidate bounded actual record, trusted exact archive and source required, low-rank spectral verification, real source chart candidate transport bytes',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_windows=len(X),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
