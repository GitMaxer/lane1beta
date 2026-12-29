"""Detached pure RFC17 numerical reference, exact functions from commit 71b85a97.
No live genome orchestration, issue/observe, checkpoint, restore or activation.
Source file blob 83b82eb4be9024a84e71dba448ce4d8154d38e58, lines 39–240.
Existing common RFC16 numerical dependencies checked by AST.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import numpy as np
from semantic_atlas import _ridge
from emergent_roles import _frozen
from morphogenesis import MAX_FEATURES,MAX_PRIMITIVES,primitives,validate_features
from semantic_genome import Gene,Chart,partition,digest,_loss
from genome_homeostasis import affine,_magnitude
MAX_RANK=4
MAX_ATOMS=64
MAX_SELECTED=8
AUDIT_PERIOD=16
GENE_TOL=2e-5
RIDGE=.01

def _f(x):return Fraction.from_float(float(x))


def _matrix(genes,keys,features):
    pos={f:i for i,f in enumerate(features)}
    d=genes[keys[0]].weights.shape[1];m=np.zeros((len(features),len(keys)*d))
    for j,k in enumerate(keys):
        g=genes[k]
        m[[pos[f] for f in g.features],j*d:(j+1)*d]=g.weights/g.scale[:,None]
    return m


def column_basis(matrix,max_rank=MAX_RANK):
    """Deterministic pivoted modified Gram-Schmidt on normalized existing
    slope columns, not on transfer outcomes. Reorthogonalize; retain a
    bounded number of independent directions. Return selected column and
    normalized direction; large absolute slope cannot dominate by scale.
    """
    a=np.asarray(matrix,dtype=float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():return ()
    scales=np.max(np.abs(a),axis=0);valid=scales>1e-12
    a=a[:,valid]/scales[valid] if valid.any() else np.empty((len(a),0))
    indices=np.flatnonzero(valid)
    out=[];orth=[]
    for _ in range(min(max_rank,len(indices),len(a))):
        residual=a.copy()
        for __ in range(2):
            for u in orth:residual-=u[:,None]*(u@residual)[None,:]
        norm=np.linalg.norm(residual,axis=0)
        if not len(norm):break
        j=int(np.argmax(norm))
        if norm[j]<1e-7:break
        # Freeze the original normalized column, not the residual: this
        # preserves an observed functional direction and interpretable origin.
        out.append((int(indices[j]),_frozen(a[:,j].copy())))
        orth.append(residual[:,j]/norm[j])
    return tuple(out)


@dataclass(frozen=True)
class Module:
    keys:tuple
    features:tuple
    basis:np.ndarray
    decoder:np.ndarray
    offset:np.ndarray
    bounds:tuple
    raw_macs:int
    factored_macs:int
    id:str


def module_proof(genes,keys):
    """Rank-restricted shared functional subspace. Pair or singleton, with
    overlapping OR distinct sparse feature supports (zero padding). Permit
    execution only when the actual resident support already includes the
    union and the contraction has a strict multiply-count advantage.
    Check float basis/decoder against exact rational source coefficients.
    """
    keys=tuple(sorted(keys))
    if len(keys) not in (1,2) or len(set(keys))!=len(keys):return None
    gs=[genes[k] for k in keys];g=gs[0]
    if any(v.schema!=g.schema or v.pin!=g.pin or v.weights.shape[1]!=g.weights.shape[1] for v in gs):return None
    if any(_magnitude(v) is None for v in gs):return None
    fs=tuple(sorted({f for v in gs for f in v.features}))
    try:validate_features(g.schema,fs)
    except ValueError:return None
    mat=_matrix(genes,keys,fs);d=g.weights.shape[1]
    raw=sum(len(v.features)*d for v in gs)
    pos={f:i for i,f in enumerate(fs)}
    actual=[];offset=[]
    for v in gs:
        a,b=affine(v);rows={f:row for f,row in zip(v.features,a)}
        actual.extend(tuple(rows.get(f,(Fraction(),)*d)[j] for f in fs) for j in range(d))
        offset.extend(b)
    domain=Fraction.from_float((1+g.schema.step/2+1e-12)**3)
    directions=column_basis(mat)
    if not directions:return None
    for rank in range(1,len(directions)+1):
        cost=rank*(len(fs)+d*len(gs))
        # Include one raw paired audit every AUDIT_PERIOD uses. A
        # permanent arithmetic deficit cannot be rescued by certification.
        if cost*AUDIT_PERIOD>=raw*(AUDIT_PERIOD-1):break
        basis=np.column_stack([v for _,v in directions[:rank]])
        # Refuse ill-conditioned or large projected decoder values.
        if np.linalg.cond(basis)>1e5:break
        decoder=np.linalg.lstsq(basis,mat,rcond=None)[0]
        if not np.isfinite(decoder).all() or np.max(np.abs(decoder))>1e6:continue
        offsets=np.asarray([float(q) for q in offset])
        if not np.isfinite(offsets).all():continue
        # Exact-residual L1 envelope on every column. Add conservative
        # source and two-stage binary64 contraction rounding allowances.
        rb=[[_f(v) for v in row] for row in basis]
        rd=[[_f(v) for v in row] for row in decoder]
        eps=np.finfo(float).eps
        bounds=[]
        for j,t in enumerate(actual):
            residual=sum((abs(t[i]-sum((rb[i][r]*rd[r][j] for r in range(rank)),Fraction()))
                          for i in range(len(fs))),Fraction())
            residual=domain*residual+abs(offset[j]-_f(offsets[j]))
            original=_magnitude(gs[j//d])[1][j%d]
            magnitude=float(domain)* (np.abs(basis).sum(axis=0)@np.abs(decoder[:,j]))+abs(offsets[j])
            rounding=512*eps*(len(fs)+rank+2)*max(1.,magnitude)
            bounds.append(float(residual)+4*(float(original)+rounding))
        per=tuple(max(bounds[j*d:(j+1)*d]) for j in range(len(gs)))
        if all(math.isfinite(v) and v<=GENE_TOL for v in per):
            payload=[keys,fs,basis.tolist(),decoder.tolist(),offsets.tolist(),per]
            return Module(keys,fs,_frozen(basis),_frozen(decoder),_frozen(offsets),per,raw,cost,digest(payload))
    return None


@dataclass(frozen=True)
class Atom:
    source:str
    column:int
    features:tuple
    vector:np.ndarray
    id:str


def atom_bank(genes):
    """Source coefficient columns grouped by sparse support. Partial
    directions of a gene are reusable even if the whole gene is unrelated
    to another. Deduplicate linear span within identical feature support.
    At most 64 atoms; first-birth lineage is not overwritten.
    """
    groups={}
    for k,g in sorted(genes.items()):
        if _magnitude(g) is not None:groups.setdefault(g.features,[]).append(k)
    atoms=[]
    for fs,keys in sorted(groups.items()):
        d=genes[keys[0]].weights.shape[1]
        mat=_matrix(genes,keys,fs)
        for col,v in column_basis(mat):
            src=keys[col//d];j=col%d
            identity=digest([src,j,fs,v.tolist()])
            atoms.append(Atom(src,j,fs,v,identity))
    return tuple(sorted(atoms,key=lambda a:a.id)[:MAX_ATOMS])


def _atom_design(x,features,atoms):
    pos={f:i for i,f in enumerate(features)}
    return np.column_stack([x[:,[pos[f] for f in a.features]]@a.vector for a in atoms])


def materialize(schema,pin,atoms,decoder,bias):
    fs=tuple(sorted({f for a in atoms for f in a.features}))
    validate_features(schema,fs)
    pos={f:i for i,f in enumerate(fs)}
    coef=np.zeros((len(fs),decoder.shape[1]))
    for a,row in zip(atoms,decoder):
        for f,v in zip(a.features,a.vector):coef[pos[f]]+=v*row
    return Gene(schema,pin,fs,np.zeros(len(fs)),np.ones(len(fs)),coef),np.asarray(bias)


def fit_abstraction(genes,charts,tr,sv,schema,pin):
    """Fit only an independent decoder over frozen scalar directions.
    Same measured coordinates as RFC15; selection worlds choose depth.
    The actual accepted chart is materialized into the canonical gene bank.
    """
    bank=atom_bank(genes)
    if not bank:return None
    fs=tuple(sorted({f for a in bank for f in a.features}))
    x,y,w=partition(tr,fs,schema.step);v,z,u=partition(sv,fs,schema.step)
    raw=_atom_design(x,fs,bank);vv=_atom_design(v,fs,bank)
    mean=w@raw
    centered=raw-mean
    scale=np.maximum(np.sqrt(w@(centered**2)),1e-9)
    a=centered/scale;val=(vv-mean)/scale;target=w@y;res=y-target
    null=_loss(z,target,u);best=None;chosen=[]
    for _ in range(min(MAX_SELECTED,len(bank))):
        scores=np.sum((a.T@(w[:,None]*res))**2,axis=1)
        if chosen:scores[chosen]=-np.inf
        pick=None
        for i in np.argsort(-scores,kind="stable"):
            if not np.isfinite(scores[i]):break
            support=tuple(sorted({f for j in chosen+[int(i)] for f in bank[j].features}))
            if len(support)<=MAX_FEATURES and len(primitives(support))<=MAX_PRIMITIVES:
                pick=int(i);break
        if pick is None:break
        chosen.append(pick);ix=tuple(sorted(chosen))
        coef=_ridge(a,y-target,w,ix,RIDGE)
        decoder=coef/scale[list(ix),None];bias=target-mean[list(ix)]@decoder
        selected=tuple(bank[j] for j in ix)
        gene,offset=materialize(schema,pin,selected,decoder,bias)
        pred=val[:,ix]@coef+target
        loss=_loss(z,pred,u)
        # Compare actual materialized predictor on validation too.
        pos={f:i for i,f in enumerate(fs)}
        deployed=gene.contribute(v[:,[pos[f] for f in gene.features]])+offset
        loss=max(loss,_loss(z,deployed,u))
        parents=tuple(sorted({next(c.id for c in charts if atom.source in c.genes) for atom in selected}))
        chart=Chart(schema,pin,(gene.id,),np.ones(1),offset,0.,0.,parents,"flat")
        objective=loss+.003*null*len(ix)*y.shape[1]
        detail=dict(atoms=[dict(id=t.id,source=t.source,column=t.column) for t in selected],
                    decoder=decoder.tolist(),bias=offset.tolist(),coefficients=decoder.size+len(offset),
                    available_atoms=len(bank),selection_loss=loss,selection_null=null,
                    fit_rows=len(x),selection_rows=len(v))
        item=(objective,tuple(t.id for t in selected),chart,gene,loss,detail)
        if best is None or item[:2]<best[:2]:best=item
        res=y-target-a[:,ix]@coef
    return best

# Independent detached admission wrapper. Original pure functions above are
# byte-exact selected RFC17 internals and assume one owner/schema/pin. Do not
# treat arbitrary callers' declarations as verified semantic evidence.
def qualified_fit_abstraction(genes,charts,tr,sv,schema,pin):
    from morphogenesis import Evidence
    if (type(genes)is not dict or not 1<=len(genes)<=96 or
            any(type(g)is not Gene or k!=g.id or g.schema!=schema or g.pin!=pin
                for k,g in genes.items())):
        raise ValueError('single exact source gene scope required')
    widths={g.weights.shape[1]for g in genes.values()}
    if len(widths)!=1:raise ValueError('single output width required')
    if (type(charts)not in (list,tuple) or not 1<=len(charts)<=64 or
            any(type(c)is not Chart or c.schema!=schema or c.pin!=pin or not set(c.genes)<=set(genes)
                for c in charts) or set(genes)!={k for c in charts for k in c.genes}):
        raise ValueError('exact source chart lineage required')
    if type(tr)not in (list,tuple)or type(sv)not in (list,tuple)or not 1<=len(tr)<=8 or not 1<=len(sv)<=8:
        raise ValueError('bounded source partitions required')
    rows=(*tr,*sv);n=0;cols=None
    if any(type(r)is not Evidence or type(r.world)is not str or type(r.store_digest)is not str or not r.world or not r.store_digest for r in rows):raise ValueError('typed source evidence required')
    if len({r.world for r in rows})!=len(rows)or len({r.store_digest for r in rows})!=len(rows):
        raise ValueError('distinct declared source worlds and stores required')
    for r in rows:
        if (type(r.cols)is not tuple or not 1<=len(r.cols)<=1024 or len(set(r.cols))!=len(r.cols)or
                not all(type(c)is int and 0<=c<schema.count for c in r.cols)or
                type(r.events)is not tuple or any(type(e)is not str or not e for e in r.events)or len(set(r.events))!=len(r.events)or
                not isinstance(r.codes,np.ndarray)or not isinstance(r.future,np.ndarray)or not np.issubdtype(r.codes.dtype,np.integer)or
                r.codes.ndim!=2 or r.future.ndim!=2 or r.codes.shape!=(len(r.events),len(r.cols))or
                r.future.shape!=(len(r.events),next(iter(widths)))or not 1<=len(r.events)<=4096 or
                not np.isfinite(r.codes).all()or not np.isfinite(r.future).all()or
                np.max(np.abs(r.codes.astype(float)*schema.step))>1+schema.step/2+1e-12):
            raise ValueError('bounded finite source rows required')
        if cols is None:cols=r.cols
        if r.cols!=cols:raise ValueError('matched source coordinate inventory required')
        n+=len(r.events)
    if n>8192 or n*len(cols)>2**21 or not set(primitives(tuple(f for g in genes.values()for f in g.features)))<=set(cols):
        raise ValueError('source row/coordinate budget')
    return fit_abstraction(genes,charts,tr,sv,schema,pin)
