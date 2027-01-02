import gzip,json,sys,collections,itertools
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);out={}
def load(p): return list(map(json.loads,gzip.open(p,'rt')))
def norm(x):
 x=np.asarray(x,dtype=np.float64).ravel()
 assert np.isfinite(x).all()
 return x/max(np.linalg.norm(x),1e-12)
def train(z, which,label):
 ys=sorted(set(label[i] for i in which))
 assert len(ys)==2 and all(sum(label[i]==y for i in which)==2 for y in ys)
 co=[norm(np.mean([z[i] for i in which if label[i]==y],axis=0)) for y in ys]
 def pred(x):
  d=float(x@(co[1]-co[0]));return ys[1] if d>1e-12 else ys[0] if d< -1e-12 else None
 return [pred(x) for x in z]
for seed in (2203,2213):
 for arm in ('equal','focus','opposite'):
  tag=f'{seed}-{arm}';p=root/f'{tag}-results'
  main=load(p/f'{tag}-main.jsonl.gz');credit=load(p/f'{tag}-credit.jsonl.gz')
  m=[z for z in main if z['stage']=='free' and z['label']=='after_A360'];c={z['case']:z for z in credit if z['stage']=='source_receipt'and z['label']=='after_A360'}
  assert len(c)==len(m)==16 and len({z['case']for z in m})==16
  maps=collections.defaultdict(list); labels={k:[] for k in ('target','assignment','role')};which=[];groups=collections.defaultdict(list)
  for i,z in enumerate(m):
   r=z['row'];v=c[z['case']];assert v['eventful'] and v['qualified'] and r['full_rank'][0]['eventful'] and v['ticks']==r['full_rank'][0]['frame_ticks']
   arr=np.asarray(v['afferents']);mass=np.asarray(v['mass']);u=np.asarray(v['native_u']);assert len(arr) in (3,4) and arr.shape[1:]==(4,64) and mass.shape==(len(arr),4) and u.shape==(64,);dur=len(arr);arr=np.pad(arr,((0,4-dur),(0,0),(0,0)));mass=np.pad(mass,((0,4-dur),(0,0)))
   d=r['distributions'][0];assert d['position']==0 and d['read']['sha']==r['full_rank'][0]['feature_sha256'];actual=np.asarray(d['read']['values']);assert actual.shape==(516,)
   f={'decoder_read':actual,'source_native_u':u,'phase_zone':arr,'phase_only':arr.sum(axis=1),'zone_only':arr.sum(axis=0),'mass_only':mass,'duration_only':np.eye(2)[dur-3]}
   for k,x in f.items():maps[k].append(norm(x))
   for k in labels:labels[k].append(r[k])
   if r['split']=='train':which.append(i)
   groups[r['pair']].append(i)
  assert len(which)==4 and len(groups)==8 and all(len(v)==2 for v in groups.values())
  assert len({(labels['assignment'][i],labels['role'][i])for i in which})==4
  ymap={(labels['assignment'][i],labels['role'][i]):labels['target'][i] for i in which}
  hold=sorted(set(range(16))-set(which))
  def stats(pred,y):
   return {'train':sum(pred[i]==y[i]for i in which),'heldout':sum(pred[i]==y[i]for i in hold),'joint_heldout':sum(all(pred[i]==y[i]for i in g)for g in groups.values()if all(i in hold for i in g)),'prediction':pred}
  y=labels['target'];sham=y.copy()
  iy0=min(i for i in which if y[i]==min(y));iy1=min(i for i in which if y[i]==max(y));sham[iy0],sham[iy1]=sham[iy1],sham[iy0]
  rmap={}
  for k,vector in maps.items():
   p0,p1,p2=(train(vector,which,labels[t])for t in ('target','assignment','role'))
   pf=[ymap.get((a,b))for a,b in zip(p1,p2)];ps=train(vector,which,sham)
   rmap[k]={t:stats(p,labels[t])for t,p in [('target',p0),('assignment',p1),('role',p2)]}|{'factorized_target':stats(pf,y),'sham_target':stats(ps,y)}
  out[tag]={'train':which,'heldout':hold,'cases':[z['case']for z in m],'native_exact':sum(z['row']['exact_eos']for z in m),'native_joint_heldout':sum(all(m[i]['row']['exact_eos']for i in g)for g in groups.values()if all(i in hold for i in g)),'maps':rmap}
print(json.dumps(out,indent=2))
