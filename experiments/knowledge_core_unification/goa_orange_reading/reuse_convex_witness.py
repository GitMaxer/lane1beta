"""R35 exact same-check retained geometry, no cross-call authority/cache."""
from __future__ import annotations
from dataclasses import dataclass,field
import hashlib,time
import numpy as np
from ..goa_orange_integration.fast_directed_score_bounds import FastDirectedBounds
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from .reviewed_witness_vertices import (_ReviewedSynthetic,_check_batch,_frozen,patch_reviewed_best,
    reviewed_fast_bounds,reviewed_coordinate_box,merge_center_rows,merge_coordinate_rows)
from .independent_witness_gate import rectangular_center_gate,rectangular_independent_pairs
from .cross_witness_bounds import rectangular_witness_gaps
from .joint_source_model import FACES,D

@dataclass(frozen=True)
class _LocalRetained:
    context_sha:str
    cell_sha:str
    cell_refs:tuple=field(compare=False)
    possible:tuple
    current:tuple
    best:tuple
    worst:tuple
    batch:_ReviewedSynthetic=field(compare=False)
    center:FastDirectedBounds
    box:tuple|None=field(compare=False)
    digest:str
    retained_bytes:int
    integrity_bytes:int
    execution_permitted:bool=field(default=False,init=False)

def _digest(context_sha,cell_sha,possible,current,best,worst,batch,center,box):
    h=hashlib.sha256();h.update(repr((context_sha,cell_sha,possible,current,best,worst,batch.digest,center)).encode())
    if box is not None:
        for a in box:h.update(a.tobytes())
    return h.hexdigest()
def _cell_digest(cells):
    if type(cells)is not tuple:raise ValueError('explicit current cell object inventory')
    h=hashlib.sha256()
    for c in cells:
        if type(c)is not TriangleEnvelope:raise ValueError('current cell type changed')
        h.update(repr((c.depths,c.codes,c.logical_bits,c.engine)).encode())
        for a,shape in ((c.vertices,(FACES,3,3)),(c.offset,(FACES,3)),(c.scales,(FACES,))):
            if type(a)is not np.ndarray or a.dtype!=np.float64 or a.shape!=shape or a.flags.writeable:raise ValueError('current retained cell geometry changed')
            h.update(a.tobytes())
    return h.hexdigest()

def retain_failed_geometry(context,possible,current,best,worst,batch,center,box,cells):
    """Only synchronous caller-local data; retained after a failed proof."""
    _check_batch(batch)
    if type(center)is not FastDirectedBounds:raise ValueError('exact retained center')
    frozenbox=None if box is None else tuple(_frozen(a)for a in box)
    # Logical retained numeric payload including typed geometry, canonical
    # packets, row center tuple entries and explicit optional box arrays.
    n=len(center.lower);count=batch.vertices.nbytes+sum(map(len,batch.packets))+2*n*FACES*8+n*(5+FACES)*8+len(repr((possible,current,best,worst)).encode())
    if frozenbox is not None:count+=sum(a.nbytes for a in frozenbox)
    cellsha=_cell_digest(cells);digest=_digest(context.proof_sha,cellsha,possible,current,best,worst,batch,center,frozenbox)
    integrity=count+sum(c.vertices.nbytes+c.offset.nbytes+c.scales.nbytes for c in cells)
    return _LocalRetained(context.proof_sha,cellsha,cells,possible,current,best,worst,batch,center,frozenbox,digest,count,integrity)

def verify_retained(s,context,possible,current,cells):
    if type(s)is not _LocalRetained or s.context_sha!=context.proof_sha or s.possible!=possible or s.current!=current:raise ValueError('retained current exclusion scope changed')
    if type(cells)is not tuple or len(cells)!=len(s.cell_refs)or any(a is not b for a,b in zip(cells,s.cell_refs,strict=True))or _cell_digest(cells)!=s.cell_sha:raise ValueError('current retained cell owner/content changed')
    _check_batch(s.batch)
    if s.box is not None and any(type(a)is not np.ndarray or a.dtype!=np.float64 or a.flags.writeable or a.shape!=(len(s.center.lower),D)for a in s.box):raise ValueError('retained coordinate box altered')
    if _digest(s.context_sha,s.cell_sha,s.possible,s.current,s.best,s.worst,s.batch,s.center,s.box)!=s.digest:raise ValueError('retained witness geometry changed')

def prove_reused_fallback(prepared,x,theta,rad,max_ref,cells,known,available,current_prefix,context,source,target,retained,best_points):
    from .missing_ambiguity_witness import IrreducibleWitness
    from .current_exclusion_witness import verify_current_exclusions
    start=time.process_time_ns();possible,current,checkbytes=verify_current_exclusions(context,prepared,x,theta,rad,max_ref,current_prefix,known,available,source,target)
    verify_retained(retained,context,possible,current,cells)
    verifyms=(time.process_time_ns()-start)/1e6;n=len(cells);m=len(possible)
    rows,patch=patch_reviewed_best(retained.batch,known,possible,retained.best,best_points)
    if not rows or patch is None:raise ValueError('noncorner fallback had no changed reviewed rows')
    wb=sum(map(len,patch.packets));setupms=(time.process_time_ns()-start)/1e6
    new=reviewed_fast_bounds(prepared,patch);b=merge_center_rows(retained.center,new,rows)
    basebytes=wb+len(rows)*(16+FACES*8)+2*FACES*8
    contextbytes=checkbytes+context.context_bytes
    def result(pairs,npairs,logical,gate):
        pairs=tuple(sorted(current+tuple(pairs)))
        return IrreducibleWitness(len(pairs)==n,pairs,retained.best,retained.worst,len(rows),npairs,wb,logical,gate,setupms,0,patch.array_bytes,current,len(current),contextbytes,verifyms,best_points,
                                  reused_center_rows=n+m-len(rows),recomputed_center_rows=len(rows),reuse_integrity_bytes=retained.integrity_bytes)
    if not rectangular_center_gate(b.lower,b.upper,possible):
        return result((),0,basebytes+(n+m)*8,'negative')
    basebox=retained.box if retained.box is not None else reviewed_coordinate_box(prepared,retained.batch)
    lo,hi=merge_coordinate_rows(basebox,reviewed_coordinate_box(prepared,patch),rows);boxbytes=lo.nbytes+hi.nbytes
    independent=rectangular_independent_pairs(x,theta,rad,max_ref,b.lower,b.upper,lo,hi,possible)
    if len(independent)==m:return result(independent,0,basebytes+boxbytes+(n+m)*8+3*m*8,'positive')
    gap=rectangular_witness_gaps(x,theta,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi,m)
    pairs=[]
    for row,i in enumerate(possible):
        choices=[j for j in range(n)if j!=i and gap[row,j]>0.]
        if choices:
            j=max(choices,key=lambda j:(gap[row,j],-j));pairs.append((i,j,float(gap[row,j])))
    return result(pairs,m*n,basebytes+boxbytes+gap.nbytes+(n+m)*8+3*m*8,'fallback')
