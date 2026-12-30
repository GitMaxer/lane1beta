"""A22 active partial annotation endpoint, synthetic and measured aggregate-only."""
import argparse,hashlib,importlib.util,json,resource,sys,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'wave_a20'/'experiment_a20.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='aaafe934fbc3f45267df37a789e8767fe88af34cafe3e223ce5ab1ade559d4b6';sys.path.insert(0,str(ROOT/'wave_a20'));sys.path.insert(0,str(ROOT/'wave_a19'))
from experiment_a19 import lda_weights,arm,stats,statsize,size,probs,known_products,AX,D,A,B,CAL,TEST,OLD,NEW
from experiment_a20 import lda_shrink
POLICIES=('random','uncertainty','diversity','context_coverage','oracle');SEEDS=(521,523)
def world_endpoint(seed):
 rng=np.random.default_rng(seed);freq=np.arange(1,OLD+1,dtype=float)**-1.2;freq/=freq.sum();code=rng.normal(size=(AX,NEW,12));mode=rng.normal(size=code.shape);sc=np.exp(rng.uniform(-1.0,.8,size=code.shape));shiftcode=rng.normal(size=code.shape);mix=rng.normal(size=(AX,12,D))/np.sqrt(12*AX);inter=rng.normal(size=(12,D))/np.sqrt(12)
 def sample(n,new=False,held=False,shift=False,force_new=False):
  y=rng.choice(OLD,(n,AX),p=freq)
  if new:y[rng.random((n,AX))<.08]=OLD
  if force_new:y[np.arange(n),rng.integers(AX,size=n)]=OLD
  if held:y[:,0]=1;y[:,1]=2
  else:
   bad=(y[:,0]==1)&(y[:,1]==2)
   while bad.any():y[bad,1]=rng.choice(OLD,int(bad.sum()),p=freq);bad=(y[:,0]==1)&(y[:,1]==2)
  prevalence=.25+.5*(y%2);prevalence=1-prevalence if shift else prevalence;sign=np.where(rng.random((n,AX))<prevalence,1.,-1.);x=np.zeros((n,D))
  for j in range(AX):
   z=code[j,y[:,j]]+.9*sign[:,j,None]*mode[j,y[:,j]]+.55*sc[j,y[:,j]]*rng.normal(size=(n,12));
   if shift:z+=.65*shiftcode[j,y[:,j]]
   x+=z@mix[j]
  x+=.45*(code[0,y[:,0]]*code[1,y[:,1]])@inter+rng.normal(0,.65,size=x.shape);x=np.tanh(.65*x)+.2*x
  if shift:x[:,:16]+=.4*x[:,16:32]*sign[:,0,None]
  return x,y,sign
 def partial(x,y,s,stage):
  p=.8-.045*np.minimum(y,7)-.20*(y==OLD)+.10*(x[:,:AX]>0)-.12*(s<0)-.06*stage;return np.where(rng.random(y.shape)<np.clip(p,.12,.95),y,-1)
 xa,ya,sa=sample(A);xb,yb,sb=sample(B,new=True,shift=True);oa=partial(xa,ya,sa,0);ob=partial(xb,yb,sb,1)
 for j in range(AX):
  ix=rng.permutation(np.flatnonzero(ob[:,j]==OLD));assert len(ix)>=16;ob[ix[16:],j]=-1
 del ya,sa,sb
 c1,y1,_=sample(CAL//2,new=True,shift=True);c2,y2,_=sample(CAL//2,held=True);xv=np.r_[c1,c2];yv=np.r_[y1,y2];del c1,c2,y1,y2
 parts=[sample(4000),sample(2000,shift=True),sample(3000,held=True,shift=True),sample(3000,new=True,shift=True,force_new=True)];xt=np.concatenate([q[0]for q in parts]);yt=np.concatenate([q[1]for q in parts]);del parts
 mu=xa.mean(0);sd=np.maximum(xa.std(0),1e-8)
 for x in (xa,xb,xv,xt):x-=mu;x/=sd
 return xa,oa,xb,ob,xv,yv,xt,yt,yb,dict(scaler_bytes=mu.nbytes+sd.nbytes,A_observed=(oa>=0).sum(0).tolist(),B_observed=(ob>=0).sum(0).tolist(),new_support=(ob==OLD).sum(0).tolist())
class Endpoint:
 def __init__(self,true,obs,limit,oracle=False,oracle_positive=None):
  self._truth=true.copy();self._observed=obs.copy();self.limit=limit;self.oracle=oracle;self.oracle_positive=oracle_positive;self.used=0
 def reveal(self,ids,axis):
  ids=np.asarray(ids);assert ids.ndim==1 and np.issubdtype(ids.dtype,np.integer)
  if len(set(ids))!=len(ids)or self.used+len(ids)>self.limit or np.any(ids<0)or np.any(ids>=len(self._observed))or np.any(self._observed[ids,axis]>=0):raise ValueError('duplicate/foreign/budget event')
  y=self._truth[ids,axis].copy();self._observed[ids,axis]=y;self.used+=len(ids);return y
 def oracle_choose(self,ids,axis,n,rng):
  if not self.oracle:raise ValueError('endpoint peek denied')
  flag=self._truth[ids,axis]==OLD if self.oracle_positive is None else self.oracle_positive[ids];i=rng.permutation(ids[flag]);j=rng.permutation(ids[~flag]);return np.r_[i,j][:n]
def rank(x):return rankdata(x,method='average')/max(len(x),1)
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def context_code(obs,axis):
 ids=[i for i in range(obs.shape[1])if i!=axis];return (obs[:,ids]+1)@np.power(10,np.arange(len(ids)),dtype=np.int64)
def selector(policy,x,obs,axis,ids,n,W,b,rng):
 if len(ids)<n:raise ValueError('insufficient candidates')
 if policy=='random':return rng.permutation(ids)[:n]
 p=softmax(np.column_stack((x[ids],np.ones(len(ids))))@W,axis=1);entropy=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)/np.log(p.shape[1]);
 if policy=='uncertainty':return ids[np.argsort(-entropy,kind='stable')[:n]]
 z=norm(x[ids]);counts=b[-1];mu=norm((b[:-1]/counts).T);distance=np.maximum(0,1-(z@mu.T).max(1));used=np.zeros(len(ids),bool);selected=[]
 if policy=='context_coverage':
  pattern=context_code(obs,axis);known,cnt=np.unique(pattern[obs[:,axis]>=0],return_counts=True);idx=np.searchsorted(known,pattern[ids]);match=(idx<len(known))&(known[np.minimum(idx,len(known)-1)]==pattern[ids]);coverage=np.ones(len(ids));coverage[match]=1/np.sqrt(1+cnt[idx[match]]);rare=p@(1/np.sqrt(np.maximum(counts,1)));base=.4*rank(entropy)+.3*rank(rare)+.3*rank(coverage)
 else:base=np.zeros(len(ids))
 for _ in range(n):
  score=rank(distance)if policy=='diversity'else .5*base+.5*rank(distance);score[used]=-np.inf;i=int(np.argmax(score));used[i]=True;selected.append(ids[i]);distance=np.minimum(distance,np.maximum(0,1-z@z[i]))
 return np.array(selected,int)
def update(G,b,W,x,axis,y):
 a=np.column_stack((x,np.ones(len(x))));G[axis]+=a.T@a;b[axis]+=a.T@np.eye(b[axis].shape[1])[y];W[axis]=lda_weights([G[axis]],[b[axis]])[0]
def run_synthetic(seed):
 xa,oa,xb,ob,xv,yv,xt,yt,hidden,prov=world_endpoint(seed);G,b=stats(np.r_[xa,xb],np.r_[oa,ob],NEW);W=lda_weights(G,b);before=probs(W,xt);cv=probs(W,xv);known0=known_products(np.r_[oa,ob]);rng=np.random.default_rng(seed+3000);pool=[np.sort(rng.permutation(np.flatnonzero(ob[:,j]<0))[:2048])for j in range(AX)];results={}
 for policy in POLICIES:
  t=time.perf_counter();g=[z.copy()for z in G];v=[z.copy()for z in b];w=[z.copy()for z in W];obs=ob.copy();E=Endpoint(hidden,ob,384,oracle=policy=='oracle');r=np.random.default_rng(seed+4000);found=np.zeros(AX,int);queries=set();untouched=0
  for wave in range(4):
   for j in range(AX):
    ids=pool[j][obs[pool[j],j]<0];chosen=E.oracle_choose(ids,j,16,r)if policy=='oracle'else selector(policy,xb,obs,j,ids,16,w[j],v[j],r);labels=E.reveal(chosen,j);obs[chosen,j]=labels;found[j]+=int(np.sum(labels==OLD));queries.update(chosen.tolist());other=[(g[k].tobytes(),v[k].tobytes(),w[k].tobytes())for k in range(AX)if k!=j];update(g,v,w,xb[chosen],j,labels);assert other==[(g[k].tobytes(),v[k].tobytes(),w[k].tobytes())for k in range(AX)if k!=j];untouched+=1
  wall=time.perf_counter()-t;assert E.used==384;final=probs(w,xt);fv=probs(w,xv);known1=known_products(np.r_[oa,obs]);out=arm(before,final,cv,fv,yv,yt,known0,known1,prov['scaler_bytes']+size(W),prov['scaler_bytes']+size(w),statsize(G,b),statsize(g,v));rg,rb=stats(np.r_[xa,xb],np.r_[oa,obs],NEW);rw=lda_weights(rg,rb);delta=max(float(np.max(np.abs(a-b)))for a,b in zip(w,rw));assert delta<1e-8;results[policy]=dict(query_new_per_axis=found.tolist(),query_new_total=int(found.sum()),queried_entities=len(queries),untouched_operations=untouched,replay_weight_delta=delta,selection_update_s=wall,metrics=out)
 return dict(seed=seed,source=prov,query_budget=384,pool_size=[len(z)for z in pool],models=results)
# Measured secondary panel: exact A21 loaders and generic balanced LDA.
def load21():
 p=ROOT/'wave_a21'/'experiment_a21.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='e320c3928b0de203c76c81cc83ea4ad768fe68c243e2cbd2103e8525ec60c492';s=importlib.util.spec_from_file_location('measured_a21',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def measured_split(C,mapping,c,name):
 rng=np.random.default_rng((461 if name=='a16'else 467)+2*c+3001);uval=int(np.flatnonzero(np.all(mapping==1-mapping[c],axis=1))[0])if name=='a16'else ((c//3+1)%6)*3+(c%3+1)%3;nt=3 if name=='a16'else 2;nv=2 if name=='a16'else 1;tr=[];va=[];te=[];pool=[]
 for k in range(len(mapping)):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:nt]);pool.append(q[nt]);va.extend(q[nt+1:nt+1+nv]);te.extend(q[nt+1+nv:])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));pool=np.r_[pool,q[:2]].astype(int);te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,pool,te]))==len(C);return tr,va,pool,te,uval

def run_measured(name,M):
 if name=='a16':X,Y,C,mapping,prov=M.M16.source(ROOT/'wave_a16'/'mice.csv');mod=M.M16
 else:X,Y,C,prov=M.M17.source(ROOT/'wave_a17'/'gsalc.zip');mapping=np.array([[a,b]for a in range(6)for b in range(3)]);mod=M.M17
 K=Y.max(0)+1;rows=[];budget=4 if name=='a16'else 6
 for c in range(len(mapping)):
  tr,va,pool,te,uval=measured_split(C,mapping,c,name);x,_=mod.preprocess(X,tr);rng=np.random.default_rng(9001+c);obs=Y[pool].copy();missing=rng.integers(len(K),size=len(pool));obs[np.arange(len(pool)),missing]=-1;part=np.where(obs<0,np.nan,obs);G,b=M.stats(np.r_[x[tr],x[pool]],np.r_[Y[tr],part],K);W=M.lda(G,b);known=np.unique(C[tr]);cut=mod.cut if name=='a16'else mod.calibrate;v=M.lda_scores(W,x[va],mapping);tc,fa=cut(v,C[va],known);before=M.lda_scores(W,x[te],mapping);initial=mod.measure(before,Y[te],C[te],known,tc);anchor=(before[0]==Y[te])&np.isin(C[te],known)[:,None];schedule=[];remaining=np.bincount(missing,minlength=len(K));
  while len(schedule)<budget:
   for j in range(len(K)):
    if remaining[j]>0 and len(schedule)<budget:schedule.append(j);remaining[j]-=1
  results={}
  for policy in POLICIES:
   E=Endpoint(Y[pool],obs,budget,oracle=policy=='oracle',oracle_positive=C[pool]==c);oo=obs.copy();g=[z.copy()for z in G];b0=[z.copy()for z in b];w=[z.copy()for z in W];r=np.random.default_rng(10003+c);new=0;t=time.perf_counter()
   for j in schedule:
    ids=np.flatnonzero(oo[:,j]<0);i=E.oracle_choose(ids,j,1,r)if policy=='oracle'else selector(policy,x[pool],oo,j,ids,1,w[j],b0[j],r);y=E.reveal(i,j);oo[i,j]=y;new+=int(np.sum(C[pool[i]]==c));a=np.column_stack((x[pool[i]],np.ones(len(i))));g[j]+=a.T@a;b0[j]+=a.T@np.eye(K[j])[y];w[j]=M.lda([g[j]],[b0[j]])[0]
   z=M.lda_scores(w,x[te],mapping);out=mod.measure(z,Y[te],C[te],known,tc);out['old_retained']=int(np.sum(anchor&(z[0]==Y[te])));out['old_anchor']=int(anchor.sum());out['queried_unseen_combo']=new;out['selection_update_s']=time.perf_counter()-t;rg,rb=M.stats(np.r_[x[tr],x[pool]],np.r_[Y[tr],np.where(oo<0,np.nan,oo)],K);rw=M.lda(rg,rb);out['replay_delta']=max(float(np.max(np.abs(a-b)))for a,b in zip(w,rw));assert out['replay_delta']<1e-8;results[policy]=out
  rows.append(dict(combo=c,val_combo=uval,budget=budget,pool=len(pool),counts=[len(tr),len(va),len(te)],initial=initial,models=results))
 return dict(dataset=name,source=prov,rows=rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();syn=[]
 for s in SEEDS:
  r=run_synthetic(s);syn.append(r);print(s,{k:(v['query_new_total'],round(v['metrics']['calibrated']['regions']['new_label']['after']['new_label_recall'],4))for k,v in r['models'].items()},flush=True)
 M=load21();measured=[]
 for name in ('a16','a17'):
  q=run_measured(name,M);measured.append(q);print(name,{k:sum(r['models'][k]['unknown_axes_correct']for r in q['rows'])for k in POLICIES},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=syn,measured=measured,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
