import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y437.audit import features,identify
from .chart import chart,predict
MODES=('stock','temporal','collapsed','sham')
def run(data):
 r=data['runs'];lookup={(x['mode'],x['source_index'],x['prompt_index']):x for x in r};assert len(lookup)==192
 ys=np.stack([lookup['stock',i,0]['field'] for i in range(12)]).astype(float);out={}
 for mode in MODES:
  ms=np.asarray([[features(lookup[mode,i,j])[0] for j in range(4)] for i in range(12)]);ss=np.asarray([[features(lookup[mode,i,j])[1] for j in range(4)] for i in range(12)])
  if mode=='stock':base_m=ms.copy();base_s=ss.copy()
  out[mode]={}
  for name,f in (('mesh_raw',ms),('spikes_raw',ss),('mesh_delta',ms-base_m),('spikes_delta',ss-base_s)):
   coeff=[];reg=[]
   for j in range(4):
    c,v=chart(f[:8,j],f[8:,j]);coeff.append(c);reg.append(v)
   z=np.stack(coeff,axis=1);p=predict(z[:,2:].reshape(8,8),ys[:8]);target=np.repeat(ys[8:],2,axis=0);base=ys[:8].mean(0);err=(p-target)**2;bm=(base-target)**2;support=target!=0
   out[mode][name]=dict(identity=identify(z[:,:2],z[:,2:]),novel=dict(mse=float(err.mean()),baseline_mse=float(bm.mean()),support_mse=float(err[support].mean()),support_baseline=float(bm[support].mean())),regularization=reg)
 return dict(seed=data['seed'],scope='retrospective source-disjoint per-prompt calibration, no new physical ticks',result=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[]
 for x in a.inputs:
  r=run(json.loads(x.read_text()));r['raw_sha']=sha256(x.read_bytes()).hexdigest();out.append(r);print(r['seed'],{m:{k:(z['identity']['correct'],z['novel']['mse']) for k,z in v.items()} for m,v in r['result'].items()},flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
