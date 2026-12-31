import json
from pathlib import Path
import numpy as np
from .measure import compare
def make(width,fields,n,seed,hard=False):
    rng=np.random.default_rng(seed);X=rng.normal(size=(n,width));X/=np.linalg.norm(X,axis=1)[:,None];Y=rng.normal(size=(n,fields))
    if hard:
        X[6]=X[1];Y[6]=Y[1]
        X[9]=X[3];Y[9]=-Y[3]
        X[12]=X[4]+1e-11*X[5];X[12]/=np.linalg.norm(X[12])
        X[15]=X[2]
    return X,Y
def main():
    out=[]
    for w,d,n,hard in ((64,8,24,True),(256,32,64,False),(256,32,128,False),(512,32,128,False)):
        X,Y=make(w,d,n,36201+n,hard);r=compare(X,Y);out.append(dict(hard=hard,**r));print(w,n,hard,r['qr_qualified'],r['speed_fused'],r['speed_qr'],r['qr_max_difference'],flush=True)
    Path('experiments/knowledge_core_unification/yellow/y362/scale.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
