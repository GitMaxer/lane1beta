"""M62 official WISDM watch accel+gyro, common timestamp 20Hz windows.
No identification/biometric modelling. Activity annotations only author
stimulus and audit. Fixed physical feature views, not class features.
Within-activity motion descriptor is not a causal intervention effect.
"""
from pathlib import Path
from hashlib import sha256
import zipfile
import numpy as np
WISDM_SHA='1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695'
WISDM_OUTER_SHA='6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469'
PHRASES={
 'A':'walking forward','B':'jogging along','C':'walking on stairs','D':'sitting still','E':'standing still','F':'typing on a keyboard',
 'G':'brushing teeth','H':'eating soup','I':'eating chips','J':'eating pasta','K':'drinking from a cup','L':'eating a sandwich',
 'M':'kicking a ball','O':'catching a ball','P':'dribbling a ball','Q':'writing by hand','R':'clapping hands','S':'folding clothes'}
DT=50_000_000;N=200

def parse(z,path,person):
    out={a:[] for a in PHRASES}
    for line in z.open(path):
        fields=line.strip().rstrip(b';').split(b',')
        if len(fields)!=6:continue
        try:
            if int(fields[0])!=person:raise ValueError('foreign participant in source file')
            code=fields[1].decode();t=int(fields[2]);values=tuple(float(v) for v in fields[3:])
        except (ValueError,UnicodeDecodeError):
            continue
        if code in out and t>0 and all(np.isfinite(v) for v in values):out[code].append((t,*values))
    result={}
    for k,rows in out.items():
        if not rows:continue
        # Nanosecond integer clocks <2^53 for this official archive; preserve
        # exact timestamp integers separately from raw float observations.
        t=np.asarray([r[0] for r in rows],np.int64);v=np.asarray([r[1:] for r in rows],float)
        ix=np.argsort(t,kind='stable');t=t[ix];v=v[ix];unique=np.r_[True,np.diff(t)>0];result[k]=(t[unique],v[unique])
    return result

def aligned_windows(acc,gyro):
    ta,a=acc;tg,g=gyro
    if len(ta)<N or len(tg)<N:return []
    start=max(ta[0],tg[0]);end=min(ta[-1],tg[-1]);span=int(end-start-(N-1)*DT)
    if span<3*(N-1)*DT:return []
    def read(grid,t,v):
        j=np.searchsorted(t,grid,side='left')
        if np.any(j==0) or np.any(j>=len(t)):return None
        # Never bridge large gaps; bounded interpolation from measured rows.
        if np.max(t[j]-t[j-1])>3*DT:return None
        frac=(grid-t[j-1])/(t[j]-t[j-1]);return v[j-1]+frac[:,None]*(v[j]-v[j-1])
    windows=[]
    for f in (.30,.70):
        for off in (0,-.025,.025,-.05,.05,-.10,.10):
            t0=int(start+span*(f+off));grid=t0+np.arange(N,dtype=np.int64)*DT
            aa=read(grid,ta,a);gg=read(grid,tg,g)
            if aa is None or gg is None:continue
            windows.append((t0,np.c_[aa/9.80665,gg]));break
    if len(windows)!=2 or windows[1][0]-windows[0][0]<N*DT:return []
    return windows

def _channels(x):
    a=x[:,:3];w=x[:,3:];g=a.mean(0);g=g/max(np.linalg.norm(g),1e-12)
    ag=a@g;wg=w@g
    return np.c_[a,w,np.linalg.norm(a,axis=1),np.linalg.norm(w,axis=1),ag,np.sqrt(np.maximum(np.sum(a*a,axis=1)-ag*ag,0)),wg,np.sqrt(np.maximum(np.sum(w*w,axis=1)-wg*wg,0))]
def signature(x):
    x=np.asarray(x,float)
    if x.shape!=(N,6) or not np.isfinite(x).all():raise ValueError('fixed physical frame')
    channels=_channels(x);f=np.fft.rfftfreq(N,d=1/20);rows=[]
    for v in channels.T:
        z=v-v.mean();p=abs(np.fft.rfft(z))**2/N**2
        ac=[float(np.mean(z*np.roll(z,i))) for i in (1,2,4,8,16,32)]
        bands=[float(np.sum(p[(f>=l)&(f<h)])) for l,h in ((.1,.5),(.5,1),(1,2),(2,3),(3,5),(5,10.01))]
        # Signed sqrt compresses magnitude without losing sign, physical
        # amplitude retained. All 20 features exactly invariant to circular
        # temporal phase shift (within the 10s frame).
        vals=[np.mean(v),np.std(v),np.sqrt(np.mean(v*v)),np.median(v),np.quantile(v,.10),np.quantile(v,.90),np.min(v),np.max(v)]+ac+bands
        rows.extend(vals)
    # 12 channels ×20 plus16 cross-sensor moments; no labels or subject ID.
    cov=np.cov(x.T,bias=True);rows.extend(cov[np.triu_indices(6,1)]);rows.append(float(np.linalg.norm(x[:,:3].mean(0))))
    out=np.asarray(rows,float);assert out.shape==(256,)
    return np.sign(out)*np.sqrt(abs(out))
def temporal(x):
    pos=np.linspace(0,len(x)-1,42);a=np.stack([np.interp(pos,np.arange(len(x)),v) for v in np.asarray(x).T],axis=1).ravel()
    return np.pad(a,(0,4))/np.sqrt(42)
def orientation(x):
    a=np.asarray(x)[:,:3];g=a.mean(0);return np.r_[g/max(np.linalg.norm(g),1e-12),np.std(a,0),np.std(x[:,3:],0)]
def features(x):return dict(temporal=temporal(x),signature=signature(x),orientation=orientation(x))

def load(path):
    if sha256(path.read_bytes()).hexdigest()!=WISDM_SHA:raise ValueError('official WISDM inner archive pin')
    events={};missing={}
    with zipfile.ZipFile(path) as z:
        for person in range(1600,1651):
            a=parse(z,f'wisdm-dataset/raw/watch/accel/data_{person}_accel_watch.txt',person)
            g=parse(z,f'wisdm-dataset/raw/watch/gyro/data_{person}_gyro_watch.txt',person)
            n=0
            for code in PHRASES:
                if code not in a or code not in g:continue
                windows=aligned_windows(a[code],g[code])
                if len(windows)!=2:continue
                events[person,code]={'views':tuple(features(x) for t,x in windows),'frame_start':tuple(int(t) for t,x in windows),'source':tuple(f'watch:{person}:{code}:{t}' for t,x in windows)};n+=1
            if n!=len(PHRASES):missing[person]=len(PHRASES)-n
    complete=sorted(p for p in range(1600,1651) if p not in missing)
    return events,complete,missing
