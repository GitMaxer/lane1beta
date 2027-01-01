"""Independent g gain modulation at fixed per-slot dose and immutable factual h.
Only within-slot relative gain is conveyed; cross-slot gain magnitude is normalized.
"""
import numpy as np
EXP=22

def allocate(p,total):
    a=np.asarray(p,dtype=float);idx=np.flatnonzero(a>0);out=np.zeros(len(a),dtype=np.int64)
    if np.any(a<0) or not np.isfinite(a).all() or total<len(idx) or total>2**24:raise ValueError('infeasible positive slot allocation')
    if not len(idx):
        if total:raise ValueError('dose without support')
        return out
    r=(total-len(idx))*a[idx]/a[idx].sum();f=np.floor(r).astype(np.int64);out[idx]=f+1
    rem=int(total-out.sum());order=idx[np.argsort(-(r-f),kind='stable')];out[order[:rem]]+=1
    assert out.sum()==total and np.array_equal(out>0,a>0)
    return out

def schedule(codecs,field,g,dose=.9,*,sham=False):
    f=np.asarray(field,dtype=float);gg=np.asarray(g,dtype=float)
    if f.shape!=(2,128) or gg.shape!=(8,) or not np.isfinite(f).all() or not np.isfinite(gg).all() or np.any(f<0) or np.any(gg<0) or not np.isclose(gg.sum(),1):raise ValueError('typed immutable field and g')
    raw=[];weighted=[]
    for z,c in enumerate(codecs):
        a=np.zeros((c.ticks,c.k));a.flat[:len(c.positions)]=f[z,list(c.positions)];mask=np.zeros(128,bool);mask[list(c.positions)]=True
        if np.any(f[z,~mask]!=0):raise ValueError('omitted support')
        gslot=np.zeros_like(a);gslot.flat[:len(c.positions)]=[gg[(z*128+p)//32] for p in c.positions]
        if np.any((a>0)&(gslot<=0)):raise ValueError('omitted g support')
        raw.append(a/np.asarray(c.gains));weighted.append(a*gslot/np.asarray(c.gains))
    total=sum(x.sum() for x in raw)
    if total<=0:raise ValueError('empty field')
    ds=[];scales=[];mass_units=[]
    for c,a,w in zip(codecs,raw,weighted):
        d=np.zeros((c.ticks+1,c.width),dtype='f4');sc=[];units=[]
        for i in range(c.ticks):
            target=int(round(dose*a[i].sum()/total*2**EXP));u=allocate(w[i],target);sc.append((target/2**EXP)/w[i].sum() if target else 1.);units.append(target)
            if sham:u=np.roll(u,1)
            d[i+1,list(c.electrodes)]=u.astype('f4')/2**EXP
        ds.append(d);scales.append(sc);mass_units.append(units)
    return ds,tuple(tuple(s) for s in scales),tuple(tuple(x) for x in mass_units)
