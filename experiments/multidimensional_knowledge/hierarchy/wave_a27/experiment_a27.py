"""A27 synthetic sensory geometry, no native encoding claim."""
import argparse,hashlib,json,sys,resource,time
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'wave_a26'/'experiment_a26.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='1a851a99dd2e9538209db4bce68f9c1205c33accf52f9d246f240e24882021fc';sys.path.insert(0,str(p.parent))
from experiment_a26 import robust,multigate,align,supervised_sub,discover,AX,D,R,OLD,unit,stats,lda,aug,gate,measure
from scipy.special import softmax
SEEDS=(599,601)
def world(seed,entangled):
 rng=np.random.default_rng(seed);Q=np.linalg.qr(rng.normal(size=(D,AX*R)),mode='reduced')[0];bases=[Q[:,j*R:(j+1)*R]for j in range(AX)];code=rng.normal(size=(AX,9,R));common=rng.normal(size=(D,R));common=np.linalg.qr(common)[0];inter=rng.normal(size=(R,D))/np.sqrt(R)
 if entangled:bases=[np.linalg.qr(q+.55*common)[0]for q in bases]
 def labels(n,kind='old',axis=None):
  y=rng.integers(OLD,size=(n,AX));bad=(y[:,0]==1)&(y[:,1]==2)
  while bad.any():y[bad,1]=rng.integers(OLD,size=int(bad.sum()));bad=(y[:,0]==1)&(y[:,1]==2)
  if kind=='held':y[:,0]=1;y[:,1]=2
  if kind in ('new','val_unknown','test_unknown'):
   idx=rng.integers(AX,size=n)if axis is None else np.full(n,axis);y[np.arange(n),idx]={'new':6,'val_unknown':7,'test_unknown':8}[kind]
  return y
 def render(y,nuis):
  x=nuis.copy()
  for j in range(AX):x+=code[j,y[:,j]]@bases[j].T
  if entangled:x+=.3*(code[0,y[:,0]]*code[1,y[:,1]])@inter;x=np.tanh(.8*x)+.2*x
  return x+rng.normal(0,.14,size=x.shape)
 def samples(n,kind='old',axis=None):
  y=labels(n,kind,axis);return render(y,rng.normal(0,.23,size=(n,D))),y
 def pair(n,kind,forced=None,raw=False):
  y=labels(n,'held'if kind=='held_single'else 'old');z=y.copy();a=rng.integers(AX,size=n)if forced is None else forced.copy();nuis=rng.normal(0,.23,size=(n,D));nuis2=nuis.copy()
  if kind=='role_swap':
   same=y[:,0]==y[:,1];y[same,1]=(y[same,1]+1)%OLD;z=y.copy();z[:,0]=y[:,1];z[:,1]=y[:,0];assert np.all(np.sum(z!=y,axis=1)==2)
  elif kind not in ('nochange','nuisance'):
   z[np.arange(n),a]=(y[np.arange(n),a]+rng.integers(1,OLD,size=n))%OLD
   if kind=='multi':b=(a+rng.integers(1,AX,size=n))%AX;z[np.arange(n),b]=(y[np.arange(n),b]+rng.integers(1,OLD,size=n))%OLD
   if kind=='new_single':z[np.arange(n),a]=8
   if kind not in ('held_single','new_single'):
    # Keep training and ordinary witness contexts free of the withheld pair.
    bad=(z[:,0]==1)&(z[:,1]==2);rows=np.flatnonzero(bad)
    for i in rows:
     for j in ([int(a[i])]if kind!='multi'else [int(a[i]),int(b[i])]):
      if j in (0,1):
       forbidden=1 if j==0 else 2;opts=[v for v in range(OLD)if v!=y[i,j]and v!=forbidden];z[i,j]=opts[0];break
    assert not np.any((z[:,0]==1)&(z[:,1]==2))
   assert np.all(np.sum(z!=y,axis=1)==(2 if kind=='multi'else 1))
  if kind=='nuisance':nuis2=rng.normal(0,.23,size=nuis.shape)
  xx=render(y,nuis);zz=render(z,nuis2);return (xx,zz,a)if raw else (zz-xx,a)
 return samples,pair

def rff(x,W,sigma):
 z=unit(x)@W*sigma;return np.column_stack((np.cos(z),np.sin(z)))/np.sqrt(W.shape[1])
def geometry(encode,panels):
 out={};duration=0.
 for name,(x,z)in panels.items():
  a=unit(x);b=unit(z);raw=np.sum(a*b,1);t=time.perf_counter();u=unit(encode(x));v=unit(encode(z));duration+=time.perf_counter()-t;c=np.sum(u*v,1);near=(raw>=.7)&(raw<=.9);rawm=b@a.T;em=v@u.T;rawtop=np.argpartition(rawm,-5,axis=1)[:,-5:];etop=np.argpartition(em,-5,axis=1)[:,-5:];overlap=np.mean([len(set(a)&set(b))/5 for a,b in zip(rawtop,etop)]);out[name]=dict(raw_cos_mean=float(raw.mean()),encoded_cos_mean=float(c.mean()),cosine_mae=float(np.mean(np.abs(raw-c))),near_n=int(near.sum()),near_raw_mean=float(raw[near].mean())if near.any()else None,near_encoded_mean=float(c[near].mean())if near.any()else None,raw_same_source_top1=float(np.mean(rawm.argmax(1)==np.arange(len(x)))),encoded_same_source_top1=float(np.mean(em.argmax(1)==np.arange(len(x)))),raw_top5_overlap=float(overlap))
 return out,duration

def run(seed,ent):
 samples,pair=world(seed,ent)
 def linked(n,kind):
  if kind=='conflict':a,v,j=pair(n,'single',raw=True);b,w,_=pair(n,'single',(j+1)%AX,raw=True)
  elif kind=='role_swap':a,v,j=pair(n,kind,raw=True);b,w,_=pair(n,kind,raw=True)
  else:a,v,j=pair(n,kind,raw=True);b,w,_=pair(n,kind,j,raw=True)
  return a,v,b,w,j
 a,v,b,w,_=linked(10000,'single');d1=v-a;d2=w-b;c1,c2,c3,c4,_=linked(2000,'single');n1,n2,n3,n4,_=linked(2000,'nochange');t=time.perf_counter();U,_,cl,chosen,rec=robust(d1,d2,c2-c1,c4-c3,seed);disctime=time.perf_counter()-t;xa,ya=samples(8000);Ua,al=align(U,xa,ya);perm=[next(i for i,v in enumerate(U)if v is u)for u in Ua];s=xa-xa.mean(0);_,P=np.linalg.eigh(s.T@s);P24=P[:,-24:];P48=P[:,-48:];z1=unit(d1);z2=unit(d2);z1-=z1@P24@P24.T;z2-=z2@P24@P24.T;ad=[]
 for j in perm:
  m=cl==j;u=z1[m];v=z2[m];_,q=np.linalg.eigh(u.T@u+v.T@v);ad.append(q[:,-R:])
 T=np.column_stack([P24]+[np.sqrt(.5)*q for q in ad]);sup=supervised_sub(xa,ya);S=np.column_stack(sup);omega=np.random.default_rng(seed+5050).normal(size=(D,24));encoders={'raw':(lambda x:x,0,None),'highfreq':(lambda x:rff(x,omega,12),omega.nbytes,None),'lowfreq':(lambda x:rff(x,omega,1),omega.nbytes,None),'pca24':(lambda x:x@P24,P24.nbytes,None),'pca48':(lambda x:x@P48,P48.nbytes,None),'typed_sparse':(lambda x:x@T,T.nbytes,[np.r_[np.arange(24),np.arange(24+j*R,24+(j+1)*R)]for j in range(AX)]),'typed_global':(lambda x:x@T,T.nbytes,None),'supervised_sparse':(lambda x:x@S,S.nbytes,[np.arange(j*R,(j+1)*R)for j in range(AX)])}
 panels={}
 for k in ('nochange','held_single','role_swap','multi','nuisance','new_single'):
  x,z,_=pair(512,k,raw=True);panels[k]=(x,z)
 geom={}
 for k,(f,n,_)in encoders.items():g,sec=geometry(f,panels);geom[k]=dict(panels=g,encode_s=sec,encoder_bytes=n)
 # Role attribution is a separate contrastive test, not a feature supplied to classifiers.
 wpan={k:linked(1000,k)for k in ('held_single','new_single','role_swap','multi','nuisance','conflict')};pairout={};pca_blocks,_=align([P24[:,j*R:(j+1)*R]for j in range(AX)],xa,ya)
 # High-frequency encoding learns same matched-difference method, not raw role evidence.
 hf=encoders['highfreq'][0];hU,_,_=discover(hf(w)-hf(b),seed);hUa,hal=align(hU,hf(xa),ya)
 for name,U0,f in [('typed_raw',Ua,lambda x:x),('grouped_pca_raw',pca_blocks,lambda x:x),('supervised_raw',sup,lambda x:x),('highfreq_discovered',hUa,hf)]:
  pp={k:(f(z)-f(x),f(u)-f(y),j)for k,(x,z,y,u,j)in wpan.items()};pairout[name]=multigate(U0,f(c2)-f(c1),f(c4)-f(c3),f(n2)-f(n1),f(n4)-f(n3),pp)
 B=[samples(16,'new',axis=j)[0]for j in range(AX)];ca,yca=samples(1000);cb,ycb=samples(1000,'new');cc,ycc=samples(1000,'val_unknown');xv=np.r_[ca,cb,cc];yv=np.r_[yca,ycb,ycc];tests={k:samples(1000,k)for k in ('old','held','new','test_unknown')};rows={}
 for name,(f,mem,idx)in encoders.items():
  z=f(xa);mu=z.mean(0);sd=np.maximum(z.std(0),1e-8);z=(z-mu)/sd;indices=[np.arange(z.shape[1]) for _ in range(AX)]if idx is None else idx
  def enc(x):return (f(x)-mu)/sd
  def pred(W,x):a=enc(x);return [softmax(aug(a[:,indices[j]])@w,axis=1)for j,w in enumerate(W)]
  t=time.perf_counter();G=[];rhs=[];W=[]
  for j,i in enumerate(indices):g,h=stats(z[:,i],ya[:,j],OLD);G.append(g);rhs.append(h);W.append(lda(g,h))
  init=time.perf_counter()-t;W0=[v.copy()for v in W];t=time.perf_counter();delta=0.;untouched=0
  for j,i in enumerate(indices):
   other=[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,rhs,W))if k!=j];zz=enc(B[j])[:,i];a=aug(zz);G[j]+=a.T@a;rhs[j]=np.pad(rhs[j],((0,0),(0,1)));rhs[j][:,6]+=a.sum(0);W[j]=lda(G[j],rhs[j]);assert other==[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,rhs,W))if k!=j];untouched+=1;rg,rb=stats(np.r_[z[:,i],zz],np.r_[ya[:,j],np.full(16,6)],7);delta=max(delta,float(np.max(np.abs(W[j]-lda(rg,rb)))))
  wall=time.perf_counter()-t;assert delta<1e-8;c0=gate(pred(W0,xv),yv);c1v=gate(pred(W,xv),yv);out={}
  for k,(x,y)in tests.items():a,p=measure(pred(W0,x),y,c0);b1,q=measure(pred(W,x),y,c1v);out[k]=dict(before=a,after=b1,old_anchor=int(p.sum()),old_retained=int(np.sum(p&q)))
  rows[name]=dict(regions=out,inference_bytes=int(mem+mu.nbytes+sd.nbytes+sum(w.nbytes for w in W)),stats_bytes=sum(g.nbytes for g in G)+sum(v.nbytes for v in rhs),initial_fit_s=init,partial_update_replay_s=wall,untouched=untouched,replay_delta=delta)
 return dict(seed=seed,entangled=ent,discovery_s=disctime,alignment=al,highfreq_alignment=hal,chosen_restart=chosen,geometry=geom,pair=pairout,models=rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  for e in (False,True):
   r=run(s,e);rows.append(r);print(s,e,{k:(round(v['regions']['held']['after']['joint_exact'],4),round(v['regions']['new']['after']['new_recall'],4),round(r['geometry'][k]['panels']['held_single']['cosine_mae'],4))for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
