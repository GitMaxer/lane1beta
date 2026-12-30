import json,sys,hashlib,math
from pathlib import Path
import numpy as np
from conformal_hdc import PrototypeConformal,MODES

def summarize(model,x,y):
 out=dict(n=len(x),covered=0,singleton=0,singleton_correct=0,empty=0,multi=0)
 for a,k in zip(x,y):
  c=model.shadow(a);out['covered']+=int(k in c);out['empty']+=int(not c);out['singleton']+=int(len(c)==1);out['singleton_correct']+=int(len(c)==1 and c[0]==k);out['multi']+=int(len(c)>1)
 return out

def synthetic(seed):
 r=np.random.default_rng(seed);K=8;D=516;p=r.integers(0,2,(K,D),dtype=np.int8)*2-1
 def gen(n,noise):
  y=np.repeat(np.arange(K),n);x=p[y].copy();x[r.random(x.shape)<noise]*=-1;return x,y
 x,y=gen(24,.18);cx,cy=gen(32,.18);a,ay=gen(128,.18);b,by=gen(128,.35);c,cc=gen(128,.45);u=r.integers(0,2,(1024,D),dtype=np.int8)*2-1;near=p[r.integers(0,K,1024)].copy();near[r.random(near.shape)<.24]*=-1;unk=np.full(len(u),-1);out={}
 for mode in MODES:
  m=PrototypeConformal(x,y,[f'f{i}'for i in range(len(x))],cx,cy,[f'c{i}'for i in range(len(cx))],'synthetic',mode,.1);out[mode]=dict(threshold=m.threshold,exchangeable=summarize(m,a,ay),shift35=summarize(m,b,by),shift45=summarize(m,c,cc),unrelated=summarize(m,u,unk),near_unknown=summarize(m,near,unk))
 return dict(seed=seed,results=out)

def native(path):
 raw=path.read_bytes();r=json.loads(raw);verified=json.loads(path.with_name(path.stem+'_VERIFIED.json').read_text());assert verified['source_sha']==hashlib.sha256(raw).hexdigest() and verified['status']=='complete';require=r['status']=='complete'and r['arms']['typed']['root_restored'];assert require;a=r['arms']['typed'];pre=a['evaluations']['A6'];post=a['evaluations']['B3'];fit=r['A'][:2];cal=r['A'][2:];owner=r['root_sha']+':A6';post_owner=r['root_sha']+':B3'
 def row(z,k):
  v=z[k]['rows'][0];f=np.array(v.get('feature',[]),dtype=np.float32);assert v['eventful']and f.shape==(516,)and np.any(f);return f,int(z[k]['expected_ids'][0])
 fx,fy=zip(*(row(pre,k)for k in fit));cx,cy=zip(*(row(pre,k)for k in cal));out={}
 for alpha in(.1,.34):
  for mode in MODES:
   m=PrototypeConformal(fx,fy,fit,cx,cy,cal,owner,mode,alpha);q={}
   for name,z,keys,epoch in [('held_A',pre,r['AH'],owner),('untrained_B',pre,r['B']+r['BH'],owner),('stale_A',post,r['A']+r['AH'],post_owner),('negative',a['negative'],list(a['negative']),post_owner)]:
    rows=[]
    for k in keys:
     v=z[k]['rows'][0];f=np.array(v.get('feature',[]),dtype=np.float32);bound=bool(z[k]['preparation'][0].get('bound'));target=z[k]['expected_ids'][0];native_correct=z[k]['correct']
     if f.shape!=(516,)or not v['eventful']or not np.any(f):rows.append(dict(sid=k,eventful=bool(v['eventful']),feature_available=False,source_bound=bound,strict_status='stale_model' if epoch!=owner else 'feature_unavailable',native_correct=native_correct));continue
     pred=m.predict(f,epoch,bound);shadow=m.shadow(f);rows.append(dict(sid=k,eventful=True,feature_available=True,source_bound=bound,target=target,shadow=shadow,strict_status=pred.status,strict_candidates=pred.candidates,native_correct=native_correct))
    q[name]=rows
   out[f'{alpha}:{mode}']=dict(threshold=None if math.isinf(m.threshold)else m.threshold,uninformative=math.isinf(m.threshold),n_cal=m.n_cal,rows=q)
 return dict(seed=r['seed'],source_sha=hashlib.sha256(raw).hexdigest(),fit=fit,cal=cal,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);b=Path(__file__).parent;res=dict(status='complete',synthetic=[synthetic(s)for s in(9231,9233,9237,9239)],native=[native(b/f'HDC06_NATIVE_{s}.json')for s in(8921,8923)]);out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
