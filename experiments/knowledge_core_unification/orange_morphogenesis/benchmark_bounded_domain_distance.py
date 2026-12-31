"""M65 actual WISDM signature rows, exact bounded direct distances.
Separate processes measure peak RSS, no identity-based computation.
"""
from pathlib import Path
import argparse,json,resource,time,subprocess,sys
from hashlib import sha256
import numpy as np
from .latent_physical_domains import distances
from .wisdm_sensor_geometry import WISDM_SHA

def sample(path,n,mode):
    z=np.load(path,allow_pickle=False);x=z['signature'][:n,0,:].copy();c=z['signature'][:n,1,:].copy();del z
    base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t=time.perf_counter()
    d=np.sum((x[:,None,:]-c[None,:,:])**2,axis=2) if mode=='direct' else distances(x,c)
    return dict(n=len(x),mode=mode,score_sha=sha256(d.tobytes()).hexdigest(),argmin_sha=sha256(d.argmin(1).tobytes()).hexdigest(),seconds=time.perf_counter()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,baseline_peak_kib=base)
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--cache',type=Path,required=True);c.add_argument('--out',type=Path);c.add_argument('--worker',choices=('direct','bounded'));c.add_argument('--n',type=int);a=c.parse_args()
    if a.worker:print(json.dumps(sample(a.cache,a.n,a.worker)),flush=True)
    else:
        rows=[]
        for n in (128,192,306,576,906):
            for mode in ('direct','bounded') if n<=306 else ('bounded',):
                p=subprocess.run([sys.executable,'-m',__spec__.name,'--cache',str(a.cache),'--worker',mode,'--n',str(n)],capture_output=True,text=True)
                r=json.loads(p.stdout) if p.returncode==0 else dict(n=n,mode=mode,exit=p.returncode);rows.append(r);print(r,flush=True)
        for n in (128,192,306):
            d,b=[r for r in rows if r['n']==n];assert d.get('score_sha',None)==b['score_sha'] and d.get('argmin_sha')==b['argmin_sha'] if 'score_sha' in d else True
        a.out.write_text(json.dumps(dict(scope='actual independent WISDM motion signatures exact direct arithmetic, process RSS and wall time only',archive_sha=WISDM_SHA,panels=rows),indent=2,sort_keys=True)+'\n')
