"""One fixed observed physical Mesh event and support-preserving tangent diagnostic."""
import numpy as np
from ..y292.envelope import recurrent

def forward(prior,spikes,zone_weights,zone_state,ach,p_release,ne_gain,ztargets,rtargets,zw,rw,base):
    p=np.asarray(prior,dtype='<f4');s=np.asarray(spikes,dtype='<f4');z=np.asarray(zone_weights,dtype='<f4');cs=np.asarray(zone_state,dtype='<f4');ng=np.asarray(ne_gain,dtype='<f4')
    zt=np.asarray(ztargets);rt=np.asarray(rtargets);zw=np.asarray(zw,dtype='<f4');rw=np.asarray(rw,dtype='<f4')
    if p.shape!=(128,) or s.shape!=(2,128) or cs.shape!=(2,3) or z.shape!=(2,) or ng.shape!=(2,) or zt.shape!=zw.shape or zt.shape[:2]!=(2,128) or not np.isfinite(s).all() or not np.isfinite(z).all() or not np.isfinite(cs).all() or not np.isfinite(ng).all() or zt.dtype.kind not in 'iu' or np.any((zt<0)|(zt>=128)) or not np.isfinite(zw).all() or np.any(zw<0):raise ValueError('physical snapshot')
    zone=np.zeros((2,128),dtype='<f4')
    for j in range(2):np.add.at(zone[j],zt[j].ravel(),(np.maximum(s[j],0.)[:,None]*zw[j]).ravel())
    local=np.clip(cs[:,0],0.,1.)/(np.float32(1.)+(np.maximum(cs[:,1],0.)/np.float32(.35))**2)
    release=np.float32(max(0.,min(2.,float(p_release))))
    qualified=zone*np.maximum(z,0.)[:,None]*local[:,None]*ng[:,None]*release
    rec=recurrent(p,rt,rw,base,ach)
    winner=qualified.max(0);which=qualified.argmax(0)
    out=np.clip(np.maximum(winner,rec),0.,2.)
    src=np.where(out>0.,np.where(rec>winner,-2,which),-1)
    retention=np.float32(max(.35,min(.92,base*(.75+.5*max(0.,min(2.,ach))))))
    return out,src,qualified,rec,np.maximum(z,0.)*local*ng*release,retention

def tangent(credit,prior,spikes,zt,rt,zw,rw,physical,margin=2e-6):
    out,src,z,r,gain,retention=physical;c=np.asarray(credit,float);p=np.asarray(prior,float);spikes=np.asarray(spikes,float)
    if c.shape!=(128,) or not np.isfinite(c).all():raise ValueError('credit')
    active=(out>margin)&(out<2.-margin)
    zwin=np.zeros((2,128),bool)
    for i in range(2):zwin[i]=active&(src==i)&(z[i]>z[1-i]+margin)&(z[i]>r+margin)
    rwin=active&(src==-2)&(r>z.max(0)+margin)
    dz=np.empty_like(zw,dtype=float)
    for i in range(2):dz[i]=np.maximum(spikes[i],0.)[:,None]*gain[i]*c[zt[i]]*zwin[i][zt[i]]
    dr=retention*.15*p[:,None]*c[rt]*rwin[rt]
    def support_project(g,w):
        mask=w>0;g=np.where(mask,g,0.);mean=g.sum(-1,keepdims=True)/np.maximum(mask.sum(-1,keepdims=True),1)
        return np.where(mask,g-mean,0.)
    return support_project(dz,zw),support_project(dr,rw),int(zwin.sum()+rwin.sum())

def matched_dose(zw,rw,dz,dr,norm):
    size=float(np.sqrt(np.sum(dz*dz)+np.sum(dr*dr)))
    if size<=1e-15 or norm<=0:return zw.copy(),rw.copy(),0.,False
    scale=norm/size;limit=scale
    for w,g in ((zw,dz),(rw,dr)):
        if np.any(g<0):limit=min(limit,float(np.min(-w[g<0]/g[g<0]))*.99)
        if np.any(g>0):limit=min(limit,float(np.min((1.-w[g>0])/g[g>0]))*.99)
    q=(zw.astype(float)+limit*dz).astype('<f4');r=(rw.astype(float)+limit*dr).astype('<f4')
    if not np.array_equal(q>0,zw>0) or not np.array_equal(r>0,rw>0):raise ValueError('support changed')
    actual=float(np.sqrt(np.sum((q.astype(float)-zw)**2)+np.sum((r.astype(float)-rw)**2)))
    return q,r,actual,abs(actual-norm)<=max(2e-7,1e-4*norm)
