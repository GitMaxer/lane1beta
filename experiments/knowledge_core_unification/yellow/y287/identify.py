import argparse,json
from pathlib import Path
import numpy as np
from .receipts import paired
from .phase import evaluate
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for path in a.paths:
        d=json.loads(path.read_text());rows,checks=paired(d);r=dict(seed=d['capture']['seed'],checks=checks,evaluation=evaluate(rows))
        diag={}
        for part in ('fit','val','gaincal','held'):
            z=np.stack([v['z'] for v in rows if v['split']==part]) if any(v['split']==part for v in rows) else None
            if z is not None:
                rms=np.sqrt(np.mean(np.sum(z*z,axis=2),axis=0))
                cs=(z[:,1:]*z[:,:-1]).sum(2)/np.maximum(np.linalg.norm(z[:,1:],axis=2)*np.linalg.norm(z[:,:-1],axis=2),1e-30)
                diag[part]=dict(rms=rms.tolist(),successive_cosines=cs.mean(0).tolist())
        r['physical_diagnostic']=diag;res.append(r);print(r['seed'],checks,r['evaluation'].get('held_gate'),flush=True)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
