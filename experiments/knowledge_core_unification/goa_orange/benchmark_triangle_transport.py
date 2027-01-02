"""G73 triangle-cell affine transport on fresh real actor/action splits.

Shared source cell transported to two separately fitted target charts. Exact
mapped-coordinate containment vs actual target prediction error separately.
No unknown target reconstruction or learned-map certificate.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from fractions import Fraction
import numpy as np
from .triangle_transport import triangle_cell,box_cell,simplex_box,AffineImage,joint_image,support_bounds,exact_support_oracle,encode_source,triangular_envelope
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_pamap2_sync import PAMAP2_SHA
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES

SEEDS={'MHEALTH':(15013,15017,15031,15053,15061,15073),'PAMAP2':(15101,15107,15121,15131,15137,15139)}
DEPTHS=(2,4,6)


def prepare(mhealth,pamap,out):
    out.mkdir(parents=True,exist_ok=True);mh,_=extract_mhealth(mhealth);pd=json.loads(Path(pamap).read_bytes());assert pd['archive_sha']==PAMAP2_SHA
    datasets={'MHEALTH':mh,'PAMAP2':[(u,a,k,np.asarray(x))for u,a,k,x in pd['rows']]};cases=[]
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});nf,nc,nk=(5,2,8)if ds=='MHEALTH'else (4,2,5)
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F,C,H=tuple(map(int,u[:nf])),tuple(map(int,u[nf:nf+nc])),tuple(map(int,u[nf+nc:]));known=tuple(map(int,aa[:nk]))
            for i in range(3):
                j,k=tuple(v for v in range(3)if v!=i);stem=f'{ds}-{seed}-source{i}';src=out/(stem+'-src.npz');arrays={};target={}
                for name,group in (('fit',F),('cal',C),('held',H)):
                    rr=[r for r in rows if r[0]in group and (name!='fit'or r[1]in known)]
                    arrays.update({name+'_x':np.asarray([r[3][i]for r in rr]),name+'_g':np.asarray([r[0]for r in rr]),name+'_act':np.asarray([r[1]for r in rr]),name+'_id':np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in rr])})
                    p=out/(stem+'-'+name+'-targets.npz');np.savez(p,y=np.asarray([np.stack((r[3][j],r[3][k]))for r in rr]),ids=arrays[name+'_id']);target.update({name+'_path':p.name,name+'_sha':file_hash(p)})
                np.savez(src,**arrays);cases.append(dict(dataset=ds,seed=seed,source=i,targets=(j,k),known=known,fit=F,cal=C,held=H,source_path=src.name,source_sha=file_hash(src),**target))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.affine-triangle-transport.v1',mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=file_hash(pamap),cases=cases),sort_keys=True,indent=2))


def fit_maps(X,Y,g):
    start=perf_counter();losses=[{f:[]for f in CHOICES}for _ in range(2)]
    for group in sorted(set(g)):
        m=g!=group;w=weights(g[m]);rawmu,raws=moments(X[m],w);_,x=encode_source(X[m],rawmu,raws);_,vx=encode_source(X[~m],rawmu,raws);xm,xs=moments(x,w);train=(x-xm)/xs;valid=(vx-xm)/xs
        for k in range(2):
            ym,ys=moments(Y[m,k],w);y=(Y[m,k]-ym)/ys;vy=(Y[~m,k]-ym)/ys
            for f in CHOICES:
                M,t=fit_ridge(train,y,g[m],f);losses[k][f].append(float(np.mean((valid@M+t-vy)**2)))
    w=weights(g);rawmu,raws=moments(X,w);p,x=encode_source(X,rawmu,raws);xm,xs=moments(x,w);maps=[]
    for k in range(2):
        f=min(CHOICES,key=lambda v:float(np.mean(losses[k][v])));ym,ys=moments(Y[:,k],w);M,t=fit_ridge((x-xm)/xs,(Y[:,k]-ym)/ys,g,f)
        # Fold the tangent input affine normalization into the fitted map.
        A=M/xs[:,None];b=t-xm@A;maps.append((A,b,ym,ys,float(f)))
    return rawmu,raws,p,x,tuple(maps),1000*(perf_counter()-start)


def directional_queries(d,seed):
    axis=np.eye(2*d);contrast=np.column_stack((np.eye(d),-np.eye(d)))/np.sqrt(2.);rng=np.random.default_rng(seed);mixed=rng.normal(size=(8,2*d));mixed/=np.linalg.norm(mixed,axis=1,keepdims=True)
    return np.vstack((axis,contrast,mixed)),len(axis),len(contrast)


def audit_cell(cell,maps,U,point,*,oracle=False):
    images=tuple(AffineImage(cell,m[0],m[1])for m in maps);joint=joint_image(images);bounds=support_bounds(joint,U);lo,hi=np.asarray(bounds.lower),np.asarray(bounds.upper);d=len(maps[0][1]);a=support_bounds(images[0],U[:,:d]);b=support_bounds(images[1],U[:,d:]);ilo=np.asarray(a.lower)+np.asarray(b.lower);ihi=np.asarray(a.upper)+np.asarray(b.upper)
    # The joint exact same-source support lies in the product of two
    # independent supports; only tiny outward pad differences possible.
    if np.any(lo<ilo-1e-8)or np.any(hi>ihi+1e-8):raise ArithmeticError('shared source support exceeds independent product')
    y=np.concatenate(tuple(point@m[0]+m[1]for m in maps));v=U@y
    if np.any(v<lo)or np.any(v>hi):raise ArithmeticError('mapped actual source not contained')
    rational=0;gap=0.
    if oracle:
        for idx in (0,d,2*d,len(U)-1):
            el,eh=exact_support_oracle(joint,U[idx]);assert Fraction.from_float(float(lo[idx]))<=el and Fraction.from_float(float(hi[idx]))>=eh
            rational+=2;gap=max(gap,float(el)-lo[idx],hi[idx]-float(eh))
    return lo,hi,ilo,ihi,joint.latent_image_bytes,joint.affine_bytes,rational,gap


def case(root,meta):
    start=perf_counter();path=root/meta['source_path'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_ms=1000*(perf_counter()-start);X=s['fit_x'];g=s['fit_g'];parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:])
    def target(name):
        p=root/meta[name+'_path'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as z:y=z['y'];assert np.array_equal(z['ids'],s[name+'_id'])
        return y,p.stat().st_size
    Y,fit_target_file_bytes=target('fit');rawmu,raws,p,x,maps,fit_ms=fit_maps(X,Y,g);d=X.shape[1];F=d//2;U,axis_count,contrast_count=directional_queries(d,meta['seed']+meta['source']*100003)
    fit_t=x.reshape(len(x),F,2);flo,fhi=fit_t.min(0),fit_t.max(0);margin=np.maximum(.10*(fhi-flo),1e-6);fitlo=flo-margin;fithi=fhi+margin;ulo,uhi=simplex_box(F)
    pcal,xcal=encode_source(s['cal_x'],rawmu,raws);ph,xh=encode_source(s['held_x'],rawmu,raws)
    maps_bytes=sum(m[0].nbytes+m[1].nbytes+m[2].nbytes+m[3].nbytes for m in maps)+rawmu.nbytes+raws.nbytes
    start=perf_counter();pred=np.column_stack(tuple(xh@m[0]+m[1]for m in maps));cp=np.column_stack(tuple(xcal@m[0]+m[1]for m in maps));full_ms=1000*(perf_counter()-start)
    digest=sha256(pred.tobytes()+cp.tobytes());arms=[]
    for depth in DEPTHS:
        depths=(depth,)*F
        for method in ('triangle','box','fit_box'):
            rows=[];start=perf_counter();rational=0;maxgap=0.;geombytes=0;imagebytes=0
            for i,point in enumerate(xh):
                key=str(s['held_id'][i]);cell=triangle_cell(triangular_envelope(ph[i],depths),key)if method=='triangle'else box_cell(point.reshape(F,2),depths,ulo if method=='box'else fitlo,uhi if method=='box'else fithi,key,method=method)
                if cell is None:rows.append(None);continue
                lo,hi,ilo,ihi,ib,ab,checks,gap=audit_cell(cell,maps,U,point,oracle=i==0);rational+=checks;maxgap=max(maxgap,gap);geombytes=cell.coordinate_bytes;imagebytes=ib
                rows.append((lo,hi,ilo,ihi));digest.update(lo.tobytes());digest.update(hi.tobytes())
            arms.append(dict(depth=depth,method=method,bits=2*depth*F,bounds=rows,ms=1000*(perf_counter()-start),rational=rational,maxgap=maxgap,geombytes=geombytes,imagebytes=imagebytes))
    commit=digest.hexdigest()
    CY,cal_target_file_bytes=target('cal');HY,held_target_file_bytes=target('held');actual=np.column_stack(tuple((HY[:,k]-m[2])/m[3]for k,m in enumerate(maps)));c_actual=np.column_stack(tuple((CY[:,k]-m[2])/m[3]for k,m in enumerate(maps)))
    cal_mse=float(weights(s['cal_g'])@np.mean((cp-c_actual)**2,axis=1));cal_base=float(weights(s['cal_g'])@np.mean(c_actual**2,axis=1));cal_gain=1-cal_mse/max(cal_base,1e-12);error=np.mean((pred-actual)**2,axis=1);truth=actual@U.T;pred_linear=pred@U.T
    # Common coverage cohort per depth: fit-adaptive box may refuse OOD,
    # triangles/universal boxes never gain fair comparison by dropping rows.
    rows=[]
    for a in arms:
        available=np.asarray([v is not None for v in a['bounds']]);common=np.logical_and.reduce([np.asarray([v is not None for v in b['bounds']])for b in arms if b['depth']==a['depth']]);n=len(xh);width=np.full((n,len(U)),np.nan);iw=np.full_like(width,np.nan);inside=np.zeros((n,len(U)),bool);mapped=np.zeros_like(inside)
        for i,v in enumerate(a['bounds']):
            if v is None:continue
            lo,hi,ilo,ihi=v;width[i]=hi-lo;iw[i]=ihi-ilo;inside[i]=(truth[i]>=lo)&(truth[i]<=hi);mapped[i]=(pred_linear[i]>=lo)&(pred_linear[i]<=hi)
        for scope in ('known','held_activity'):
            known=np.isin(s['held_act'],meta['known']);mask=known if scope=='known'else ~known;sel=mask&available;co=mask&common
            def mean(v,mask):return None if not mask.any()else float(np.mean(v[mask]))
            def ratio(v,w,mask):return None if not mask.any()else float(np.mean(v[mask])/max(float(np.mean(w[mask])),1e-12))
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],targets=meta['targets'],scope=scope,method=a['method'],depth=a['depth'],input_bits=a['bits'],full_input_bits=d*64,
                held_rows=int(mask.sum()),available_rows=int(sel.sum()),common_rows=int(co.sum()),mapped_contained=int(mapped[sel].sum()),mapped_checks=int(sel.sum())*len(U),truth_contained=int(inside[sel].sum()),truth_all_directions=int(np.all(inside[sel],axis=1).sum()),
                mean_axis_width=mean(width[:,:axis_count],sel),mean_mixed_width=mean(width[:,axis_count:],sel),common_axis_width=mean(width[:,:axis_count],co),common_mixed_width=mean(width[:,axis_count:],co),
                common_contrast_ratio_joint_vs_independent=ratio(width[:,axis_count:axis_count+contrast_count],iw[:,axis_count:axis_count+contrast_count],co),common_mixed_ratio_joint_vs_independent=ratio(width[:,axis_count:],iw[:,axis_count:],co),
                full_map_target_rms=float(np.sqrt(weights(s['held_g'][mask])@error[mask])),common_full_map_target_rms=None if not co.any()else float(np.sqrt(weights(s['held_g'][co])@error[co])),cal_mse=cal_mse,cal_gain=cal_gain,
                source_fit_rows=len(X),source_fit_bytes=X.nbytes,source_query_bytes=s['held_x'].nbytes,source_file_bytes=path.stat().st_size,source_setup_ms=source_ms,fit_target_bytes=Y.nbytes,fit_target_file_bytes=fit_target_file_bytes,
                cal_target_bytes=CY.nbytes,cal_target_file_bytes=cal_target_file_bytes,held_target_audit_bytes=HY.nbytes,held_target_audit_file_bytes=held_target_file_bytes,model_bytes=maps_bytes,source_cell_geometry_bytes=a['geombytes'],
                domain_bytes=fitlo.nbytes+fithi.nbytes if a['method']=='fit_box'else 0,materialized_image_bytes=a['imagebytes'],joint_output_interval_bytes=2*axis_count*8,
                fit_ms=fit_ms,full_map_batch_ms=full_ms,cell_support_batch_ms=a['ms'],rational_boundary_checks=a['rational'],rational_max_outward_gap=a['maxgap'],execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['mhealth_sha']==MHEALTH_SHA and m['pamap2_sha']==PAMAP2_SHA;cases=[]
    for meta in m['cases']:
        cases.append(case(a.shards,meta));print(f"{meta['dataset']} {meta['seed']} {meta['source']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=m['pamap2_cache_sha'],cases=cases),sort_keys=True,indent=2,allow_nan=False))
