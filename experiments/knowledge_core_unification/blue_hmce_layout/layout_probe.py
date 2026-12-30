"""Capacity allocation using actual frozen 64D typed geometry, no native claim."""
import argparse,hashlib,json,math,time,collections
from pathlib import Path
import numpy as np
from typed_geometry import Observation,Span,AField,BField,TypedAtlas64,Layout
SEEDS=(5603,5623,5641);LAYOUTS=((8,14,14,10,10,8),(16,12,12,8,8,8),(20,10,10,8,8,8),(28,8,8,6,6,8),(36,6,6,5,5,6));NOISE=(0.,.08,.20)
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(seed,*parts):return np.random.default_rng(np.random.SeedSequence([seed,*parts]))
def make(seed,n,split):
 g=rng(seed,n,split);out=[]
 # Distinct unregistered CAL and HELD cohorts, never in gallery.
 identities=list(range(n)) if split==0 else list(range(n))+list(range(n+(split-1)*64,n+split*64))
 for i in identities:
  for rep in range(2 if split==0 else 1):
   b=bytearray()
   def token(x):
    z=x.encode();a=len(b);b.extend(z);sp=Span(a,len(b));b.extend(b' ');return sp
   ident=token('obj-'+hashlib.sha256(f'{seed}/{i}'.encode()).hexdigest()[:18])
   aa=g.uniform(-.95,.95,size=6).round(5);bb=g.integers(0,2,size=8);ro=int(g.integers(0,4));co=int(g.integers(0,4));pa=int(g.integers(0,2))
   af=[];bf=[]
   for j,x in enumerate(aa):token('a'+str(j));af.append(AField('a'+str(j),token(f'{x:.5f}'),-1,1))
   for j,x in enumerate(bb):token('b'+str(j));label='label'+str(j);bf.append(BField('b',label,bool(x),token(label if x else '!'+label)))
   role=token('role'+str(ro));context=token('ctx'+str(co));path=tuple(token(x)for x in (('start','end')if pa==0 else('end','start')))
   src=f'{seed}/{n}/{split}/{i}/{rep}'
   o=Observation(src,0,bytes(b),ident,tuple(af),tuple(bf),role,(context,),path)
   out.append((o,i,aa,bb,ro,co,pa))
 return out
def fit_ridge(x,y):
 return np.linalg.solve(x.T@x+.1*np.eye(x.shape[1]),x.T@y)
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def embed(atlas,rr):
 return np.stack([atlas.encode(z[0],variant='fixed').typed for z in rr]).astype(np.float64)
def data(seed,n,layout,raw):
 atlas=TypedAtlas64(seed,Layout(*layout));slices=atlas.layout.slices();X=[embed(atlas,r)for r in raw];Y=[np.array([v[1]for v in r])for r in raw]
 train=X[0];ids=Y[0];gallery=np.stack([train[ids==i,slices['identity']].mean(0)for i in range(n)]);gallery=norm(gallery);m=gallery@gallery.T;np.fill_diagonal(m,-1)
 anchor_sha=[sha(x.astype('<f4'))for x in gallery];collision=len(anchor_sha)-len(set(anchor_sha))
 roles=[np.eye(4)[[v[4]for v in r]]for r in raw];ctx=[np.eye(4)[[v[5]for v in r]]for r in raw];path=[np.eye(2)[[v[6]for v in r]]for r in raw];av=[np.stack([v[2]for v in r])for r in raw];bv=[np.stack([v[3]for v in r])for r in raw]
 # Fit only actual FIT coordinates, train source noise for robustness at each level.
 out={'layout':layout,'anchor_max_cos':float(m.max()),'anchor_exact_collisions':collision,'noise':{}}
 for ni,nz in enumerate(NOISE):
  noisy=[x+nz*rng(seed,n,split,900+ni).normal(size=x.shape)for split,x in enumerate(X)]
  dec={name:fit_ridge(noisy[0][:,slices[name]],target[0])for name,target in [('a',av),('b',bv),('role',roles),('context',ctx),('path',path)]}
  fitted=[]
  for split in (1,2):
   x=noisy[split];sim=norm(x[:,slices['identity']])@gallery.T;pred=sim.argmax(1);top=sim.max(1);sort=np.partition(sim,-2,axis=1);margin=sort[:,-1]-sort[:,-2]
   known=Y[split]<n;correct=(pred==Y[split])&known
   fitted.append((x,known,correct,top,margin))
  # Cal threshold jointly score+margin, ensure zero false unknown/incorrect acceptance.
  x,k,c,top,mg=fitted[0]
  best=None
  for t in (0.,.25,.4,.5,.6,.7,.8,.9,.95,.99,.999,1.001):
   for u in (0.,.02,.04,.06,.10,.15,.25,.5):
    accept=(top>=t)&(mg>=u)
    if np.any(accept&~c):continue
    q=(int(np.sum(accept&c)),-t,-u)
    if best is None or q>best[0]:best=q,t,u
  req(best is not None,'always abstain threshold')
  rec={}
  for ix,split in enumerate((1,2)):
   x,k,c,top,mg=fitted[ix];accept=(top>=best[1])&(mg>=best[2])
   a=x[:,slices['a']]@dec['a'];b=x[:,slices['b']]@dec['b']>=.5
   ba=float((b==bv[split]).mean());ar=float(np.sqrt(((a-av[split])**2).mean()))
   ra=float(((x[:,slices['role']]@dec['role']).argmax(1)==roles[split].argmax(1)).mean())
   ca=float(((x[:,slices['context']]@dec['context']).argmax(1)==ctx[split].argmax(1)).mean())
   pa=float(((x[:,slices['path']]@dec['path']).argmax(1)==path[split].argmax(1)).mean())
   ia=float(c.sum()/k.sum());score=(ia+(1-min(ar/2,1.))+ba+ra+ca+pa)/6
   rec['cal'if split==1 else'held']=dict(identity_acc=ia,known_n=int(k.sum()),unknown_n=int((~k).sum()),accepted_correct=int((accept&c).sum()),accepted_wrong_known=int((accept&k&~c).sum()),accepted_unknown=int((accept&~k).sum()),A_rmse=ar,B_label_acc=ba,B_all_exact=float(np.all(b==bv[split],axis=1).mean()),role_acc=ra,context_acc=ca,path_acc=pa,score=score,vector_sha=sha(x),threshold=[best[1],best[2]])
  out['noise'][str(nz)]=rec
 return out
def run(seed,n):
 raw=[make(seed,n,s)for s in range(3)];ids=[set(v[0].source_id for v in x)for x in raw];req(not any(ids[i]&ids[j]for i in range(3)for j in range(i)),'source split')
 rows=[]
 for layout in LAYOUTS:
  start=time.perf_counter();q=data(seed,n,layout,raw);q['seconds']=time.perf_counter()-start;rows.append(q)
 selected=max(range(len(rows)),key=lambda i:(rows[i]['noise']['0.08']['cal']['score'],-i))
 return dict(seed=seed,n=n,source_split_sizes=[len(x)for x in raw],rows=rows,selected_on_cal=selected)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 res=[run(s,n)for s in SEEDS for n in (128,512)];a.out.write_text(json.dumps(dict(detached=True,rows=res),indent=2,allow_nan=False))
if __name__=='__main__':main()
