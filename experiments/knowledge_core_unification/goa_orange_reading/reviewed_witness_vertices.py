"""R32 exact detached synthetic vertices from reviewed immutable prefixes."""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np
import hashlib
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope,triangular_envelope
from ..goa_orange_integration.triangular_facet_wire import _pack
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import FastDirectedBounds
from .joint_source_model import D,FACES,EPS,up,down

def _canonical_batch(depths,codes):
    """Same dyadic decoder, flatten batch; no approximation."""
    d=np.asarray(depths,np.int64);c=np.asarray(codes,np.int64);shape=d.shape;d=d.ravel();c=c.ravel();eye=np.eye(3)
    o=np.zeros((len(d),3));s=np.ones(len(d))
    for step in range(int(d.max())):
        active=d>step;shift=2*np.maximum(d-step-1,0);child=(c>>shift)&3
        delta=np.where((child==3)[:,None],1.,eye[np.minimum(child,2)])
        o+=np.where(active[:,None],s[:,None]*.5*delta,0.)
        s=np.where(active,s*np.where(child==3,-.5,.5),s)
    v=o[:,None,:]+s[:,None,None]*eye
    return o.reshape(*shape,3),s.reshape(shape),v.reshape(*shape,3,3)

def _wire(d,c):
    uniform=len(set(d))==1;header=b'GT1'+bytes((len(d),d[0]if uniform else 255))
    if not uniform:header+=_pack(d,(5,)*len(d))
    return header+_pack(c,tuple(2*k for k in d))

def _frozen(x):return np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape)

@dataclass(frozen=True)
class _ReviewedSynthetic:
    depths:tuple
    codes:tuple
    vertices:np.ndarray=field(compare=False)
    packets:tuple
    review_bytes:int
    array_bytes:int
    digest:str
    execution_permitted:bool=field(default=False,init=False)

def _digest(d,c,v,w):
    h=hashlib.sha256();h.update(repr((d,c)).encode());h.update(v.tobytes())
    for z in w:h.update(z)
    return h.hexdigest()
def _check_batch(batch):
    if type(batch)is not _ReviewedSynthetic or type(batch.vertices)is not np.ndarray or batch.vertices.dtype!=np.float64 or batch.vertices.shape!=(len(batch.depths),FACES,3,3)or batch.vertices.flags.writeable or _digest(batch.depths,batch.codes,batch.vertices,batch.packets)!=batch.digest:raise ValueError('reviewed synthetic integrity mismatch')

def reviewed_synthetic(cells,known,best,worst,current_depths,current_codes,*,worst_ids=None,best_points=None):
    """Only stock typed immutable geometry + exact explicit current pins.

    Reconstruct and compare the entire current prefix in one batch;
    reject mutated attributes, altered readonly data, noncanonical codes,
    missing observed prefix or mismatched declared current pin. Output
    is synthetic local numeric geometry, not an accepted source record.
    """
    if type(cells)is not tuple or not 2<=len(cells)<=128:raise ValueError('bounded reviewed current prefix')
    n=len(cells);worst_ids=tuple(range(n))if worst_ids is None else worst_ids
    if type(worst_ids)is not tuple or not 1<=len(worst_ids)<=n or any(type(i)is not int or not 0<=i<n for i in worst_ids)or tuple(sorted(set(worst_ids)))!=worst_ids:raise ValueError('explicit distinct ordered worst candidate IDs')
    k=np.asarray(known);cd=np.asarray(current_depths);cc=np.asarray(current_codes)
    if k.shape!=(n,FACES)or k.dtype!=np.bool_ or cd.shape!=(n,FACES)or cc.shape!=(n,FACES)or cd.dtype.kind not in 'iu'or cc.dtype.kind not in 'iu':raise ValueError('exact typed current prefix')
    if not all(type(v)is tuple and len(v)==FACES and all(type(i)is int and 0<=i<=2 for i in v)for v in (best,worst)):raise ValueError('canonical hypothetical vertices')
    d=[];c=[];v=[];o=[];sc=[]
    for i,cell in enumerate(cells):
        if type(cell)is not TriangleEnvelope or cell.engine not in ('scalar','vectorized')or type(cell.depths)is not tuple or type(cell.codes)is not tuple or len(cell.depths)!=FACES or len(cell.codes)!=FACES:
            raise ValueError('typed immutable stock current cell')
        if any(type(x)is not int or not 0<=x<=16 or type(y)is not int or not 0<=y<(1<<(2*x))for x,y in zip(cell.depths,cell.codes)):raise ValueError('canonical current code')
        if tuple(map(int,cd[i]))!=cell.depths or tuple(map(int,cc[i]))!=cell.codes or cell.logical_bits!=2*sum(cell.depths):raise ValueError('current prefix pin mismatch')
        if any(not k[i,j]and cell.depths[j]!=0 for j in range(FACES)):raise ValueError('missing facet has source prefix')
        for a,shape in ((cell.vertices,(FACES,3,3)),(cell.offset,(FACES,3)),(cell.scales,(FACES,))):
            if type(a)is not np.ndarray or a.dtype!=np.float64 or a.shape!=shape or a.flags.writeable or not np.isfinite(a).all():raise ValueError('unreviewed or mutable current geometry')
        d.append(cell.depths);c.append(cell.codes);v.append(cell.vertices);o.append(cell.offset);sc.append(cell.scales)
    recon_o,recon_s,recon_v=_canonical_batch(d,c);vv=np.stack(v);oo=np.stack(o);ss=np.stack(sc)
    if vv.tobytes()!=recon_v.tobytes()or oo.tobytes()!=recon_o.tobytes()or ss.tobytes()!=recon_s.tobytes():raise ValueError('current immutable geometry differs from canonical prefix')
    reviewbytes=recon_o.nbytes+recon_s.nbytes+recon_v.nbytes+vv.nbytes+oo.nbytes+ss.nbytes+cd.nbytes+cc.nbytes
    # Analytic exact repeated-corner depth-16 templates. Every value is dyadic.
    eye=np.eye(3);template=(1.-2**-16)*eye[:,None,:]+2**-16*eye[None,:,:]
    vertexcodes=tuple(i*((1<<32)-1)//3 for i in range(3))
    best_template=None;bestbytes=0
    if best_points is not None:
        if type(best_points)is not tuple or len(best_points)!=FACES or any(type(v)is not tuple or len(v)!=3 for v in best_points):raise ValueError('explicit legal hypothetical points')
        bp=np.asarray(best_points,np.float64)
        if bp.shape!=(FACES,3)or not np.isfinite(bp).all()or (bp<0.).any()or (bp>1.).any()or not np.all(abs(bp.sum(axis=1)-1.)<=1e-12):raise ValueError('hypothetical points outside simplex')
        best_template=triangular_envelope(bp,np.full(FACES,16,dtype=int),engine='vectorized')
        bestbytes=bp.nbytes+best_template.vertices.nbytes+best_template.offset.nbytes+best_template.scales.nbytes

    worst_v=vv if len(worst_ids)==n else vv[list(worst_ids)];gatherbytes=0 if len(worst_ids)==n else worst_v.nbytes
    aug=np.concatenate((worst_v,vv),axis=0);ad=[];ac=[];row=0
    for side,(choice,ids)in enumerate(((worst,worst_ids),(best,tuple(range(n))))):
        for i in ids:
            di=list(d[i]);ci=list(c[i])
            for j in np.flatnonzero(~k[i]):
                j=int(j);di[j]=16
                if side==1 and best_template is not None:ci[j]=best_template.codes[j];aug[row,j]=best_template.vertices[j]
                else:ci[j]=vertexcodes[choice[j]];aug[row,j]=template[choice[j]]
            ad.append(tuple(di));ac.append(tuple(ci));row+=1
    packets=tuple(_wire(x,y)for x,y in zip(ad,ac,strict=True))
    frozen=_frozen(aug)
    # Logical explicit geometry allocations (not process peak): audit
    # stacks/decoded arrays, current pin bytes, template, transient and
    # retained synthetic vertex arrays. Source packets are hypothetical.
    arraybytes=reviewbytes+template.nbytes+aug.nbytes+frozen.nbytes+gatherbytes+bestbytes
    return _ReviewedSynthetic(tuple(ad),tuple(ac),frozen,packets,reviewbytes,arraybytes,_digest(tuple(ad),tuple(ac),frozen,packets))

def reviewed_fast_bounds(prepared,batch):
    """Exact stock fast_bounds arithmetic on reviewed synthetic vertices."""
    if type(prepared)is not PreparedDirectedScore or type(batch)is not _ReviewedSynthetic or not 1<=len(batch.depths)<=256 or prepared.D!=D or batch.vertices.flags.writeable:
        raise ValueError('typed reviewed synthetic batch only')
    _check_batch(batch)
    n=len(batch.depths);d=D//2
    m=np.asarray(tuple(map(float,prepared.mean))).reshape(d,2);s=np.asarray(tuple(map(float,prepared.scale))).reshape(d,2)
    a=np.asarray(tuple(map(float,prepared.a))).reshape(d,2);l=np.asarray(tuple(map(float,prepared.l))).reshape(d,2);yerr=np.asarray(tuple(map(float,prepared.yerr))).reshape(d,2)
    constant=float(prepared.constant)
    bary=batch.vertices;v=(bary@_SIMPLEX-m[None,:,None,:])/s[None,:,None,:]
    lo=v.min(axis=2);hi=v.max(axis=2);ends=np.roll(v,-1,axis=2);delta=ends-v
    aa=np.sum(a[None,:,None,:]*delta**2,axis=-1);bb=np.sum((2*a[None,:,None,:]*v+l[None,:,None,:])*delta,axis=-1)
    t=np.zeros_like(aa);np.divide(-bb,2*aa,out=t,where=aa>0);t=np.clip(t,0.,1.)
    edges=v+t[...,None]*delta
    st=np.broadcast_to((-.5*l)/np.where(a>0,a,1.),lo.shape)
    st=np.where(a[None]>0,st,(lo+hi)*.5);st=np.clip(st,lo,hi)
    z=np.concatenate((v,edges,st[:,:,None,:]),axis=2)
    gradient=2*a[None,:,None,:]*z+l[None,:,None,:]
    supports=-np.sum(a[None,:,None,:]*z**2,axis=-1)+np.einsum('nfzc,nfvc->nfzv',gradient,v).min(-1)
    L=supports.max(-1);H=np.sum(a[None,:,None,:]*v**2+l[None,:,None,:]*v,axis=-1).max(-1)
    zl=a[None]*lo**2+l[None]*lo;zh=a[None]*hi**2+l[None]*hi;zs=a[None]*st**2+l[None]*st
    BLo=np.sum(np.minimum(np.minimum(zl,zh),zs),axis=-1);BHi=np.sum(np.maximum(zl,zh),axis=-1)
    sizes=np.maximum(abs(lo),abs(hi));err=2*yerr[None]+128*np.finfo(float).eps*np.maximum(1.,sizes)
    localpad=np.sum(abs(l)[None]*err+a[None]*(2*sizes*err+err**2),axis=(1,2))
    b=(sizes+err).reshape(n,D);x=np.array(tuple(map(float,prepared.x)));theta=np.array(tuple(map(float,prepared.theta)))
    if prepared.mode=='raw_diagonal':scale=np.sum(theta[None]*(abs(x)[None]+b)**2,axis=1)
    elif prepared.mode=='cross_diagonal':scale=np.sum(2*abs(theta[:D]*x)[None]*b+theta[D:][None]*b**2,axis=1)
    else:scale=np.sum((2*abs(x)@abs(theta[:D*D].reshape(D,D)))[None]*b+theta[D*D:][None]*b**2,axis=1)
    support_scale=np.sum((6*a[None]*(sizes+err)**2+3*abs(l)[None]*(sizes+err)),axis=(1,2))
    pad=localpad+(1e-10+(128+32*D*D)*np.finfo(float).eps)*np.maximum(1.,scale+support_scale+abs(constant))
    lower=np.nextafter((constant+L.sum(-1)-pad)/D,-np.inf);upper=np.nextafter((constant+H.sum(-1)+pad)/D,np.inf)
    box_lower=np.nextafter((constant+BLo.sum(-1)-pad)/D,-np.inf);box_upper=np.nextafter((constant+BHi.sum(-1)+pad)/D,np.inf)
    if not np.isfinite(np.r_[lower,upper,box_lower,box_upper]).all():raise ValueError('unbounded directed score interval')
    lower=np.maximum(lower,box_lower);upper=np.minimum(upper,box_upper)
    return FastDirectedBounds(tuple(map(float,lower)),tuple(map(float,upper)),tuple(map(float,box_lower)),tuple(map(float,box_upper)),tuple(2*sum(d)for d in batch.depths),tuple(tuple(map(float,row))for row in np.maximum(0.,H-L)/D))

def reviewed_coordinate_box(prepared,batch):
    if type(prepared)is not PreparedDirectedScore or type(batch)is not _ReviewedSynthetic or batch.vertices.flags.writeable:raise ValueError('typed reviewed coordinate box')
    _check_batch(batch)
    m=np.asarray(tuple(map(float,prepared.mean))).reshape(FACES,2);s=np.asarray(tuple(map(float,prepared.scale))).reshape(FACES,2)
    yerr=up(np.asarray(tuple(map(float,prepared.yerr))).reshape(FACES,2))
    v=(batch.vertices@_SIMPLEX-m[None,:,None,:])/s[None,:,None,:]
    lo=v.min(axis=2);hi=v.max(axis=2);sizes=np.maximum(abs(lo),abs(hi))
    err=up(up(2*yerr[None])+up(128*EPS*np.maximum(1.,sizes)))
    lo=down(lo-err).reshape(len(batch.depths),D);hi=up(hi+err).reshape(len(batch.depths),D)
    if not np.isfinite(np.r_[lo.ravel(),hi.ravel()]).all()or (lo>hi).any()or np.max(abs(np.r_[lo.ravel(),hi.ravel()]))>1e6:raise ValueError('unsupported normalized cell extent')
    return lo,hi

def patch_reviewed_best(batch,known,worst_ids,best_vertices,best_points):
    """Call-local patch of only changed hypothetical best rows.

    The base batch is already reviewed against current immutable prefix.
    Verify its digest before selecting any row; no external source access.
    Returned patch has canonical row IDs in original rectangular order.
    """
    _check_batch(batch)
    k=np.asarray(known);n=len(k);m=len(worst_ids)
    if k.shape!=(n,FACES)or k.dtype!=np.bool_ or len(batch.depths)!=m+n or type(worst_ids)is not tuple or tuple(sorted(set(worst_ids)))!=worst_ids or any(type(i)is not int or not 0<=i<n for i in worst_ids):raise ValueError('explicit reviewed patch scope')
    if type(best_vertices)is not tuple or len(best_vertices)!=FACES or any(type(i)is not int or not 0<=i<3 for i in best_vertices):raise ValueError('explicit best corner inventory')
    if type(best_points)is not tuple or len(best_points)!=FACES or any(type(v)is not tuple or len(v)!=3 for v in best_points):raise ValueError('explicit legal hypothetical points')
    bp=np.asarray(best_points,np.float64)
    if bp.shape!=(FACES,3)or not np.isfinite(bp).all()or (bp<0.).any()or (bp>1.).any()or not np.all(abs(bp.sum(axis=1)-1.)<=1e-12):raise ValueError('hypothetical points outside simplex')
    changed=np.any(bp!=np.eye(3)[list(best_vertices)],axis=1)
    ids=tuple(map(int,np.flatnonzero(np.any(~k&changed[None,:],axis=1))))
    if not ids:return (),None
    tmpl=triangular_envelope(bp,np.full(FACES,16,dtype=int),engine='vectorized')
    rows=tuple(m+i for i in ids);vertices=batch.vertices[list(rows)].copy();d=[];c=[]
    for row,i in enumerate(ids):
        dd=list(batch.depths[m+i]);cc=list(batch.codes[m+i])
        for j in np.flatnonzero(~k[i]&changed):
            j=int(j)
            if dd[j]!=16:raise ValueError('retained hypothetical precision changed')
            cc[j]=tmpl.codes[j];vertices[row,j]=tmpl.vertices[j]
        d.append(tuple(dd));c.append(tuple(cc))
    packets=tuple(_wire(x,y)for x,y in zip(d,c,strict=True));frozen=_frozen(vertices)
    # Explicit patch allocation: input fp64 points, template arrays,
    # fancy-index temporary, copied and frozen patch arrays.
    arraybytes=bp.nbytes+tmpl.vertices.nbytes+tmpl.offset.nbytes+tmpl.scales.nbytes+3*vertices.nbytes
    patch=_ReviewedSynthetic(tuple(d),tuple(c),frozen,packets,0,arraybytes,_digest(tuple(d),tuple(c),frozen,packets))
    return rows,patch

def merge_center_rows(base,patch,rows):
    if type(base)is not FastDirectedBounds or type(patch)is not FastDirectedBounds or type(rows)is not tuple or len(rows)!=len(patch.lower)or tuple(sorted(set(rows)))!=rows or any(type(i)is not int or not 0<=i<len(base.lower)for i in rows):raise ValueError('exact center row merge scope')
    vals=[]
    for k in ('lower','upper','box_lower','box_upper','logical_bits','facet_width'):
        a=list(getattr(base,k));b=getattr(patch,k)
        for i,v in zip(rows,b,strict=True):a[i]=v
        vals.append(tuple(a))
    return FastDirectedBounds(*vals)

def merge_coordinate_rows(base,patch,rows):
    a,b=base;c,d=patch
    if a.shape!=b.shape or c.shape!=d.shape or a.ndim!=2 or a.shape[1]!=D or c.shape!=(len(rows),D)or any(not 0<=i<len(a)for i in rows):raise ValueError('exact coordinate row scope')
    lo=a.copy();hi=b.copy();lo[list(rows)]=c;hi[list(rows)]=d
    return lo,hi
