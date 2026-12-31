"""Native max-competition decomposition; historical forcing witness, never a predictor."""
import numpy as np

def recurrent(prev,targets,weights,base,ach):
    """Single-batch FP32 native causal recurrence before clamp."""
    prev=np.asarray(prev,dtype='<f4');weights=np.asarray(weights,dtype='<f4');targets=np.asarray(targets)
    if prev.shape!=(128,) or targets.ndim!=2 or targets.shape!=weights.shape or targets.shape[0]!=128 or targets.dtype.kind not in 'iu' or np.any((targets<0)|(targets>=128)) or not np.isfinite(prev).all() or not np.isfinite(weights).all() or not np.isfinite([base,ach]).all():raise ValueError('recurrent anatomy/state')
    if np.any((prev<0)|(prev>2)) or np.any(weights<0):raise ValueError('native range')
    retention=np.float32(max(.35,min(.92,base*(.75+.5*max(0.,min(2.,ach))))))
    field=np.zeros(128,dtype='<f4');np.add.at(field,targets.ravel(),(prev[:,None]*weights).ravel())
    return retention*(np.float32(.85)*prev+np.float32(.15)*field)

def decompose(current,src,prior,targets,weights,base,ach,*,atol=2e-6):
    """Observed minimum zonal envelope, with explicit ties and saturation ambiguity.

    Where final source is recurrent or silent, actual suppressed zonal drive is
    unidentifiable; set minimum compatible drive to zero, not an estimate.
    On a saturated observed zonal cell, actual drive may exceed the cap.
    """
    s=np.asarray(current,dtype='<f4');src=np.asarray(src)
    if s.shape!=(128,) or src.shape!=(128,) or src.dtype.kind not in 'iu' or np.any((src< -2)|(src>=2)) or not np.isfinite(s).all() or np.any((s<0)|(s>2)) or not np.array_equal(src==-1,s==0.):raise ValueError('observed native state')
    r=recurrent(prior,targets,weights,base,ach);cap=np.clip(r,0.,2.)
    if np.any(s+atol<cap) or np.any(abs(s[src<0]-cap[src<0])>atol):raise ValueError('incompatible physical trace')
    z=np.where(src>=0,s,0.).astype('<f4')
    out=np.clip(np.maximum(z,r),0.,2.)
    if not np.allclose(out,s,rtol=0.,atol=atol):raise ValueError('historical envelope mismatch')
    return z,dict(zonal=int(np.count_nonzero(src>=0)),suppressed_unknown=int(np.count_nonzero(src<0)),saturated=int(np.count_nonzero((src>=0)&(s==2.))),ties_wthin_tolerance=int(np.count_nonzero((src>=0)&(abs(s-cap)<=atol))),error=float(np.max(abs(out-s))))

def replay(initial,envelopes,targets,weights,base,chem):
    """Historical open-loop recurrence under already observed minimum envelopes and ACh.

    This is not an inferred future: no physical zonal inputs/chemistry can be
    reconstructed from suppressed winners alone.
    """
    if len(envelopes)!=len(chem):raise ValueError('tick alignment')
    p=np.asarray(initial,dtype='<f4');out=[]
    for z,ach in zip(envelopes,chem,strict=True):
        z=np.asarray(z,dtype='<f4')
        if z.shape!=(128,) or not np.isfinite(z).all() or np.any((z<0)|(z>2)):raise ValueError('observed envelope')
        p=np.clip(np.maximum(z,recurrent(p,targets,weights,base,float(ach))),0.,2.);out.append(p.copy())
    return np.array(out)
