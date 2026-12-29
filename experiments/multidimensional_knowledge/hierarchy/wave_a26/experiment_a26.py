"""A26 linked independent context witnesses; synthetic only."""
import argparse,hashlib,json,sys,resource,time
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
p=Path(__file__).resolve().parents[1]/'wave_a25'/'experiment_a25.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='88dec7653ebabca4bb83567561c6af172e892db6d855153fd93e5226e023f7de';sys.path.insert(0,str(p.parent))
from experiment_a25 import AX,D,R,OLD,unit,align,discover,supervised_sub,pair_score,stats,lda,aug,predict,gate,measure
SEEDS=(587,593)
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
 def pair(n,kind,forced=None):
  y=labels(n,'held'if kind=='held_single'else 'old');z=y.copy();a=rng.integers(AX,size=n)if forced is None else forced.copy();nuis=rng.normal(0,.23,size=(n,D));nuis2=nuis.copy()
  if kind not in ('nochange','nuisance'):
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
  return render(z,nuis2)-render(y,nuis),a
 return samples,pair

def energies(z,U):return np.column_stack([np.sum((z@u)**2,1)for u in U])
def robust(d1,d2,c1,c2,seed):
 z1,z2=unit(d1),unit(d2);q1,q2=unit(c1),unit(c2);v,u=np.linalg.eigh(z1.T@z1+z2.T@z2);P=u[:,-AX*R:];l=np.maximum(v[-AX*R:],1e-12);f=.5*((z1@P/np.sqrt(l))**2+(z2@P/np.sqrt(l))**2);best=None;receipts=[]
 for ss in (seed,seed+11,seed+23):
  labels=KMeans(n_clusters=AX,n_init=1,random_state=ss,max_iter=100).fit_predict(f);U=[P[:,j*R:(j+1)*R].copy()for j in range(AX)];agreement=np.ones(len(z1),bool)
  for _ in range(15):
   for j in range(AX):
    m=labels==j;a=z1[m];b=z2[m];w=np.where(agreement[m],1.,.25)
    if len(a)>=R:_,e=np.linalg.eigh(a.T@(w[:,None]*a)+b.T@(w[:,None]*b));U[j]=e[:,-R:]
   e1,e2=energies(z1,U),energies(z2,U);labels=(e1+e2).argmax(1);agreement=(e1.argmax(1)==labels)&(e2.argmax(1)==labels)
  a,b=energies(q1,U),energies(q2,U);objective=float(np.mean((a+b).max(1)*.5)+.1*np.mean(a.argmax(1)==b.argmax(1)));receipts.append(dict(seed=ss,unlabeled_validation_objective=objective,training_cluster_sizes=np.bincount(labels,minlength=AX).tolist(),train_view_agreement=float(agreement.mean())))
  if best is None or objective>best[0]:best=(objective,ss,U,labels.copy())
 return best[2],P,best[3],best[1],receipts

def multigate(U,c1,c2,n1,n2,panels):
 def calc(a,b):
  a,b=energies(unit(a),U),energies(unit(b),U);p=a.argmax(1);q=b.argmax(1);o=np.sort(a,axis=1);z=np.sort(b,axis=1);return p,q,np.minimum(o[:,-1]-o[:,-2],z[:,-1]-z[:,-2]),np.minimum(o[:,-1],z[:,-1])
 p,q,m,e=calc(c1,c2);a,b,nm,ne=calc(n1,n2);margin=float(np.quantile(nm,.95));same=p==q;energy=float(np.quantile(e[same],.10))if same.any()else np.inf;out=dict(calibration_agreement=float(same.mean()),margin_cut=margin,energy_cut=None if not np.isfinite(energy)else energy,cal_single_accept=float(np.mean(same&(m>=margin)&(e>=energy))),cal_nochange_accept=float(np.mean((a==b)&(nm>=margin)&(ne>=energy))))
 for k,(x,z,y)in panels.items():
  p,q,m,e=calc(x,z);ok=(p==q)&(m>=margin)&(e>=energy);out[k]=dict(agreement=float(np.mean(p==q)),accept=float(np.mean(ok)),correct_first=float(np.mean(p==y))if k.endswith('single')else None,correct_accepted=float(np.mean(ok&(p==y)))if k.endswith('single')else None)
 return out

def run(seed,ent):
 samples,pair=world(seed,ent)
 def linked(n,kind):
  if kind=='conflict':d,a=pair(n,'single');b,_=pair(n,'single',(a+1)%AX)
  else:d,a=pair(n,kind);b,_=pair(n,kind,a)
  return d,b,a
 d1,d2,_=linked(10000,'single');c1,c2,_=linked(2000,'single');n1,n2,_=linked(2000,'nochange');t=time.perf_counter();single,P1,cl1=discover(d1,seed);single_s=time.perf_counter()-t;t=time.perf_counter();multi,P,cl,chosen,rec=robust(d1,d2,c1,c2,seed);multi_s=time.perf_counter()-t;xa,ya=samples(8000);single_a,sa=align(single,xa,ya);multi_a,ma=align(multi,xa,ya);perm=[next(i for i,v in enumerate(multi)if v is u)for u in multi_a];base=P[:,-12:];z1=unit(d1);z2=unit(d2);z1-=z1@base@base.T;z2-=z2@base@base.T;adapters=[]
 for j in range(AX):
  m=cl==j;a=z1[m];b=z2[m];_,q=np.linalg.eigh(a.T@a+b.T@b);adapters.append(np.column_stack((base,q[:,-R:])))
 adapted=[adapters[i]for i in perm];pca=[P[:,j*R:(j+1)*R]for j in range(AX)];pca_a,pa=align(pca,xa,ya);methods={'single_sparse':single_a,'multi_sparse':multi_a,'shared_adapter':adapted,'grouped_pca':pca_a,'shared_pca':[P]*AX,'supervised_rank4':supervised_sub(xa,ya),'full_supervised':[np.eye(D)]*AX};panels={k:linked(1000,k)for k in ('held_single','new_single','multi','nochange','nuisance','conflict')};pairout={k:multigate(methods[k],c1,c2,n1,n2,panels)for k in ('single_sparse','multi_sparse','grouped_pca','supervised_rank4')}
 # Independent view first-view baseline threshold, no factor truth used.
 for k in pairout:
  U=methods[k];_,m=pair_score(U,n1);cut=float(np.quantile(m,.95));out={}
  for name,(a,b,y)in panels.items():p,e=pair_score(U,a);ok=e>=cut;out[name]=dict(accept=float(np.mean(ok)),correct=float(np.mean(p==y))if name.endswith('single')else None,correct_accepted=float(np.mean(ok&(p==y)))if name.endswith('single')else None)
  pairout[k]['single_view_gate']=out
 B=[samples(16,'new',axis=j)[0]for j in range(AX)];ca,yca=samples(1000);cb,ycb=samples(1000,'new');cc,ycc=samples(1000,'val_unknown');xv=np.r_[ca,cb,cc];yv=np.r_[yca,ycb,ycc];tests={k:samples(1000,k)for k in ('old','held','new','test_unknown')};rows={}
 for name,U in methods.items():
  t=time.perf_counter();G=[];b=[];W=[]
  for j,u in enumerate(U):g,h=stats(xa@u,ya[:,j],OLD);G.append(g);b.append(h);W.append(lda(g,h))
  init=time.perf_counter()-t;w0=[x.copy()for x in W];t=time.perf_counter();delta=0.;untouched=0
  for j,u in enumerate(U):
   other=[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,b,W))if k!=j];z=aug(B[j]@u);G[j]+=z.T@z;b[j]=np.pad(b[j],((0,0),(0,1)));b[j][:,6]+=z.sum(0);W[j]=lda(G[j],b[j]);assert other==[(g.tobytes(),v.tobytes(),w.tobytes())for k,(g,v,w)in enumerate(zip(G,b,W))if k!=j];untouched+=1;rg,rb=stats(np.r_[xa@u,B[j]@u],np.r_[ya[:,j],np.full(16,6)],7);delta=max(delta,float(np.max(np.abs(W[j]-lda(rg,rb)))))
  wall=time.perf_counter()-t;assert delta<1e-8;c0=gate(predict(w0,U,xv),yv);c1v=gate(predict(W,U,xv),yv);out={}
  for k,(x,y)in tests.items():a,p=measure(predict(w0,U,x),y,c0);b1,q=measure(predict(W,U,x),y,c1v);out[k]=dict(before=a,after=b1,old_anchor=int(p.sum()),old_retained=int(np.sum(p&q)))
  # Adapter basis counts shared global basis only once; actual implementation uses concatenated per-head arrays, also report allocated.
  allocated=sum(u.nbytes for u in {id(u):u for u in U}.values());basis=base.nbytes+AX*D*R*8 if name=='shared_adapter'else allocated;rows[name]=dict(regions=out,inference_bytes=basis+sum(w.nbytes for w in W),allocated_inference_bytes=allocated+sum(w.nbytes for w in W),stats_bytes=sum(g.nbytes for g in G)+sum(v.nbytes for v in b),initial_fit_s=init,partial_update_replay_s=wall,untouched=untouched,replay_delta=delta)
 return dict(seed=seed,entangled=ent,single_discovery_s=single_s,multi_discovery_s=multi_s,chosen_restart=chosen,restart_receipts=rec,single_alignment=sa,multi_alignment=ma,pca_alignment=pa,pair=pairout,models=rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  for e in (False,True):
   r=run(s,e);rows.append(r);print(s,e,{k:(round(v['regions']['held']['after']['joint_exact'],4),round(v['regions']['new']['after']['new_recall'],4))for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
