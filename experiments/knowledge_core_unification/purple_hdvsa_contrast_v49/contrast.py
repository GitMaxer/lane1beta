"""Offline diagnostic only. No runtime, teacher, learning or output selection."""
import math, itertools, hashlib, struct, base64
C=(1,-1,-1,1)
CELL=((0,0),(0,1),(1,0),(1,1))

def require(ok,msg):
    if not ok: raise ValueError(msg)

def norm(x): return math.sqrt(math.fsum(t*t for t in x))
def tensor(receipt):
    raw=base64.b64decode(receipt['b64'],validate=True)
    require(receipt['dtype']=='float32' and len(raw)>0 and len(raw)%4==0 and hashlib.sha256(raw).hexdigest()==receipt['sha256'],'invalid tensor bytes')
    x=struct.unpack('<'+'f'*(len(raw)//4),raw)
    require(all(map(math.isfinite,x)),'nonfinite tensor')
    return x

def rectangle(rows, *, factor_names, rivals=None, w=None, b=0.0, atol=1e-10):
    """Four externally supplied certified cells. Caller responsible for semantic factor authority;
    a rival pair and an actual shared affine readout are separate prerequisites, not inferred."""
    require(len(rows)==4 and len({tuple(r['cell']) for r in rows})==4,'need exactly four unique cells')
    require(len(factor_names)==2 and len(set(factor_names))==2,'distinct declared factors')
    rs=sorted(rows,key=lambda r:tuple(r['cell']));require(tuple(tuple(r['cell']) for r in rs)==CELL,'bad cell grid')
    require(len({r['group'] for r in rs})==1,'cross-owner/arm/seam contrast')
    require(len({r['source'] for r in rs})==4,'need distinct source receipts')
    require(all(r['source'] and r['group'] for r in rs),'missing source/group')
    out={'factor_names':list(factor_names),'group':rs[0]['group'],'sources':[r['source'] for r in rs],'status':'MEASURED','checkerboard_rivals':False,'affine_bound':None}
    if not all(r['eventful'] and r.get('x') is not None for r in rs):
        out['status']='UNASSESSED_MISSING_EVENT_OR_VECTOR';return out
    xs=[tuple(r['x']) for r in rs];d=len(xs[0]);require(d>0 and all(len(x)==d and all(map(math.isfinite,x)) for x in xs),'shape/nonfinite')
    delta=tuple(math.fsum(c*x[i] for c,x in zip(C,xs)) for i in range(d))
    distances=[norm(tuple(a-b for a,b in zip(xs[i],xs[j]))) for i,j in itertools.combinations(range(4),2)]
    den=math.sqrt(math.fsum(norm(x)**2 for x in xs))
    out.update(dimension=d,delta_norm=norm(delta),relative_delta=norm(delta)/den if den else None,
               exact_annihilator=all(z==0 for z in delta),pairwise_distances=distances,distinct_pair_count=sum(z>0 for z in distances))
    if rivals is not None:
        require(len(rivals)==2 and rivals[0]!=rivals[1],'one distinct rival pair')
        signs=[1 if r.get('target')==rivals[0] else -1 if r.get('target')==rivals[1] else None for r in rs]
        out['expected_signs']=signs
        # Both checkerboard orientations are valid.
        chk=tuple(signs)==C or tuple(signs)==tuple(-c for c in C)
        out['checkerboard_rivals']=chk
        if all(r.get('rival_scores') is not None for r in rs):
            require(all(len(r['rival_scores'])==2 and all(map(math.isfinite,r['rival_scores'])) for r in rs),'invalid rival scores')
            margins=[r['rival_scores'][0]-r['rival_scores'][1] for r in rs]
            out['score_difference']=margins
            out['score_interaction']=math.fsum(c*m for c,m in zip(C,margins))
            out['positive_target_margins']=sum(s is not None and s*m>0 for s,m in zip(signs,margins))
        if w is not None:
            require(chk,'affine bound requires checkerboard ground truth, not a template nuisance rectangle')
            require(len(w)==d and all(map(math.isfinite,w)) and math.isfinite(b) and atol>=0,'invalid readout')
            require(all(r.get('rival_scores') is not None for r in rs),'need observed same-rival scores')
            pred=[math.fsum(a*z for a,z in zip(w,x))+b for x in xs]
            err=max(abs(p-m) for p,m in zip(pred,margins));require(err<=atol,'claimed shared affine readout does not reproduce observed margins')
            upper=norm(w)*norm(delta)
            signed=math.fsum(s*m for s,m in zip(signs,margins))
            out['affine_bound']=dict(weight_norm=norm(w),upper_sum_margin=upper,observed_sum_signed_margin=signed,fit_max_abs_error=err,allowed_numerical_residual=4*atol,
                all_strict_positive_impossible_exact=out['exact_annihilator'] and err==0)
            require(signed<=upper+4*atol+1e-12*max(1,upper),'affine bound numerical inconsistency')
    else:require(w is None,'readout bound requires same rival pair')
    return out
