"""R33 current exact strict exclusion plus remaining hypothetical worlds."""
from __future__ import annotations
from dataclasses import dataclass,field,replace
import hashlib,time
import numpy as np
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore,_poly
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from .joint_source_model import D,FACES,CombinedBounds
from .reviewed_witness_vertices import reviewed_synthetic,reviewed_fast_bounds,reviewed_coordinate_box
from .independent_witness_gate import rectangular_center_gate,rectangular_independent_pairs
from .cross_witness_bounds import rectangular_witness_gaps

@dataclass(frozen=True)
class _CurrentExclusions:
    scope_sha:str
    proof_sha:str
    gap_bytes:bytes
    possible:tuple
    pairs:tuple
    context_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _scope(prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target):
    if type(prepared)is not PreparedDirectedScore or type(current_prefix)is not tuple or len(current_prefix)!=2 or type(source)is not str or type(target)is not str or source==target:raise ValueError('explicit current numeric scope')
    d,c=map(np.asarray,current_prefix);k=np.asarray(known);a=np.asarray(available);n=len(k)
    if d.shape!=(n,FACES)or c.shape!=(n,FACES)or d.dtype.kind not in 'iu'or c.dtype.kind not in 'iu'or k.shape!=(n,FACES)or k.dtype!=np.bool_ or a.shape!=(n,)or a.dtype!=np.bool_ or not a.all():raise ValueError('exact full current candidate scope')
    x=np.asarray(x,np.float64);theta=np.asarray(theta,np.float64);rad=np.asarray(rad,np.float64)
    if x.shape!=(D,)or theta.shape!=(D*D+D,)or rad.shape!=(D+1,)or not np.isfinite(np.r_[x,theta,rad,max_ref]).all():raise ValueError('bounded current coefficient scope')
    if not np.array_equal(x,np.asarray(tuple(map(float,prepared.x))))or not np.array_equal(theta,np.asarray(tuple(map(float,prepared.theta)))):raise ValueError('current prepared model/query pin changed')
    h=hashlib.sha256();count=0
    for b in (repr((source,target,prepared.mode)).encode(),d.astype('<i8').tobytes(),c.astype('<i8').tobytes(),k.tobytes(),a.tobytes(),x.astype('<f8').tobytes(),theta.astype('<f8').tobytes(),rad.astype('<f8').tobytes(),np.asarray([max_ref],'<f8').tobytes(),np.asarray(tuple(map(float,prepared.mean)),'<f8').tobytes(),np.asarray(tuple(map(float,prepared.scale)),'<f8').tobytes()):
        h.update(len(b).to_bytes(8,'big'));h.update(b);count+=8+len(b)
    return h.hexdigest(),count

def _pairs(g):
    n=len(g)
    if g.shape!=(n,n)or not np.all(np.isneginf(np.diag(g)))or not np.isfinite(g[~np.eye(n,dtype=bool)]).all():raise ValueError('complete current strict gap matrix')
    out=[];possible=[]
    for i in range(n):
        j=int(np.argmax(g[i]))
        if i!=j and g[i,j]>0.:out.append((i,j,float(g[i,j])))
        else:possible.append(i)
    if not possible:raise ValueError('contradictory current strict exclusions')
    return tuple(possible),tuple(out)

def _proof_digest(scope,raw,possible,pairs):
    h=hashlib.sha256();h.update(scope.encode());h.update(raw);h.update(repr((possible,pairs)).encode());return h.hexdigest()

def make_current_exclusions(bounds,prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target):
    """Internal state-bound snapshot after exact ordinary R27 refresh.

    Caller is the serialized detached _State, not an external source or
    authority. Current gap, prefix, query, model radius and role scope
    are pinned for this check only; no cross-call cache. 
    """
    if type(bounds)is not CombinedBounds or bounds.winner is not None:raise ValueError('current unresolved exact bounds required')
    scope,nbytes=_scope(prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target)
    g=np.asarray(bounds.shared_gap_lower,np.float64);n=len(known)
    if g.shape!=(n,n):raise ValueError('full current candidate gap inventory')
    possible,pairs=_pairs(g)
    if possible!=bounds.possible:raise ValueError('current possible set mismatch')
    raw=g.astype('<f8').tobytes();count=nbytes+len(raw)+len(repr((possible,pairs)).encode())
    return _CurrentExclusions(scope,_proof_digest(scope,raw,possible,pairs),raw,possible,pairs,count)

def verify_current_exclusions(context,prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target):
    if type(context)is not _CurrentExclusions:raise ValueError('current strict exclusion context required')
    scope,count=_scope(prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target)
    if scope!=context.scope_sha:raise ValueError('current exclusion prefix/model/query/scope changed')
    n=len(known)
    if len(context.gap_bytes)!=n*n*8:raise ValueError('current exclusion matrix size')
    g=np.frombuffer(context.gap_bytes,dtype='<f8').reshape(n,n);possible,pairs=_pairs(g)
    if possible!=context.possible or pairs!=context.pairs or _proof_digest(scope,context.gap_bytes,possible,pairs)!=context.proof_sha:raise ValueError('current exclusion proof tampered')
    return possible,pairs,count+len(context.gap_bytes)+len(repr((possible,pairs)).encode())

def prove_current_exclusion(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,*,best_points=None,retain_geometry=False):
    from .missing_ambiguity_witness import IrreducibleWitness
    n=len(cells);setup=time.process_time_ns()
    possible,current,checkbytes=verify_current_exclusions(context,prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target)
    m=len(possible);verifyms=(time.process_time_ns()-setup)/1e6
    full=TriangleEnvelope((0,)*FACES,(0,)*FACES,engine='vectorized');verts=prepared.facet_vertices(full)
    best=[];worst=[]
    for j,v in enumerate(verts):
        a=prepared.a[2*j:2*j+2];l=prepared.l[2*j:2*j+2];scores=tuple(_poly(vertex,a,l)for vertex in v)
        best.append(min(range(3),key=lambda k:(scores[k],k)));worst.append(max(range(3),key=lambda k:(scores[k],-k)))
    batch=reviewed_synthetic(cells,known,tuple(best),tuple(worst),*current_prefix,worst_ids=possible,best_points=best_points)
    wb=sum(map(len,batch.packets));reviewbytes=batch.review_bytes;arraybytes=batch.array_bytes+full.vertices.nbytes+full.offset.nbytes+full.scales.nbytes
    setupms=(time.process_time_ns()-setup)/1e6;b=reviewed_fast_bounds(prepared,batch)
    basebytes=wb+(n+m)*(16+FACES*8)+2*FACES*8
    # Current pairs are universal over all admitted completions; remaining
    # rows only acquire constructive witness, all best competitors retained.
    contextbytes=context.context_bytes+checkbytes;box=None
    def result(pairs,npairs,logical,gate):
        pairs=tuple(sorted(current+tuple(pairs)))
        r=IrreducibleWitness(len(pairs)==n,pairs,tuple(best),tuple(worst),n+m,npairs,wb,logical,gate,setupms,reviewbytes,arraybytes,current,len(current),contextbytes,verifyms,best_points if best_points is not None else())
        if not retain_geometry:return r
        if r.certified:return r,None
        from .reuse_convex_witness import retain_failed_geometry
        st=time.process_time_ns();retained=retain_failed_geometry(context,possible,current,tuple(best),tuple(worst),batch,b,box,cells)
        return replace(r,reuse_retained_bytes=retained.retained_bytes,reuse_integrity_bytes=retained.integrity_bytes,reuse_retention_cpu_ms=(time.process_time_ns()-st)/1e6),retained
    if not rectangular_center_gate(b.lower,b.upper,possible):
        return result((),0,basebytes+(n+m)*8,'negative')
    lo,hi=reviewed_coordinate_box(prepared,batch);box=(lo,hi);boxbytes=lo.nbytes+hi.nbytes
    independent=rectangular_independent_pairs(x,theta,rad,max_ref,b.lower,b.upper,lo,hi,possible)
    if len(independent)==m:return result(independent,0,basebytes+boxbytes+(n+m)*8+3*m*8,'positive')
    gap=rectangular_witness_gaps(x,theta,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi,m)
    pairs=[]
    for row,i in enumerate(possible):
        choices=[j for j in range(n)if j!=i and gap[row,j]>0.]
        if choices:
            j=max(choices,key=lambda j:(gap[row,j],-j));pairs.append((i,j,float(gap[row,j])))
    return result(pairs,m*n,basebytes+boxbytes+gap.nbytes+(n+m)*8+3*m*8,'fallback')
