"""Actual native 516D train-read span complement, detached architecture audit."""
import argparse,base64,gzip,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
from diagnose import read,unpack,req
def rows(z):
 expected=z['expected'];out=[]
 for r,d in zip(z['ranks'],[x for x in z['events']if x['stage']=='decoder_component']):
  if not r['eventful']:continue
  # Only genuine first content or learned natural EOS after correct content.
  if r['position']==0:phase='first'
  elif r['position']==1 and r['prefix']==expected[:1] and r['winner']==50256:phase='STOP'
  else:continue
  x=unpack(d['read']);req(x.size==516 and np.linalg.norm(x)>0,'actual read vector')
  out.append((phase,x.astype(np.float64)))
 return out
def metric(X,Q):
 if not X:return {'count':0}
 x=np.stack(X);res=x-(x@Q)@Q.T
 e=np.sum(res*res,axis=1)/np.sum(x*x,axis=1)
 sv=np.linalg.svd(res,compute_uv=False)
 return dict(count=len(x),median_residual_energy=float(np.median(e)),min_residual_energy=float(e.min()),max_residual_energy=float(e.max()),residual_rank=int((sv>1e-6*sv[0]).sum())if sv[0]>0 else 0)
def audit(path):
 r=read(path);s=r[0];req(r[-1]['status']=='COMPLETE','qualified source')
 a=[(z,rows(z))for z in r if z['stage']=='panel' and z['tag']=='post-A' and z['split']=='train']
 req(len(a)==16 and all(z['exact'] for z,_ in a),'old qualified training prompt inventory')
 spans={}
 for name,phases in [('first',('first',)),('first_and_STOP',('first','STOP'))]:
  X=np.stack([x for z,rs in a for q,x in rs if q in phases]);u,sv,v=np.linalg.svd(X,full_matrices=False);rank=int((sv>sv[0]*1e-6).sum());Q=v[:rank,:].T
  result={'rank':rank,'old_train_reads':len(X),'old_train_remainder':float(np.linalg.norm(X-X@Q@Q.T)),'categories':{}}
  for tag in ('final-A','final-B'):
   for split in ('train','heldout'):
    rs=[(z,rows(z))for z in r if z['stage']=='panel'and z['tag']==tag and z['split']==split]
    result['categories'][tag+'-'+split]={phase:metric([x for z,rr in rs for q,x in rr if q==phase],Q)for phase in ('first','STOP')}
  spans[name]=result
 return dict(seed=s['seed'],mode=s['mode'],spans=spans)
def main():
 p=argparse.ArgumentParser();p.add_argument('--continual',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 out={}
 for name in ('same-off','same-context','facet-off','facet-context','key-off','key-context'):out[name]=audit(a.continual/(name+'.jsonl.gz'))
 for name in ('off','context'):out['fresh-facet-'+name]=audit(a.fresh/(name+'.jsonl.gz'))
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
 for k,v in out.items():
  for n,b in v['spans'].items():print(k,n,b['rank'],'A postB first residual',b['categories']['final-A-train']['first'].get('median_residual_energy'),'B first',b['categories']['final-B-train']['first'].get('median_residual_energy'),'B STOP',b['categories']['final-B-train']['STOP'].get('median_residual_energy'))
if __name__=='__main__':main()
