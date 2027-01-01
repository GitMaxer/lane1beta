"""AGN-2 local contrast-conditioned correction multipliers (experimental).
Fixed native W and branch mask. Source-paired contrast, no target label in
learning. Exact normalized correction derivative and same update budget.
Not AGD settlement or production activation; physical component probe only.
"""
from pathlib import Path
import argparse,json,itertools,copy,time,numpy as np,torch
try:
 from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.agn import AGNEncoder
 from experiments.knowledge_core_unification.adaptive_geometric_neurodynamics.contact_transport import ContactProjector
except ModuleNotFoundError:
 from blue_contact_native.upstream.agn import AGNEncoder
 from blue_contact_native.upstream.contact_transport import ContactProjector
from ziwago.config import USNeuronCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
T=8;STEPS=12;STEP=.01;TOP=4

def signed_unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def make(seed):
 rng=np.random.default_rng(seed);tree=DendriticTree(32,64,n_branch=7,seed=seed+1);mask=(torch.arange(7)[:,None]==tree.mask[None,:]).numpy();p=ContactProjector(mask,seed+7);enc=AGNEncoder(seed+9);codes=signed_unit(rng.normal(size=(8,64))).astype(np.float32)
 keys=list(itertools.permutations(range(8),3));rng.shuffle(keys);pair=[];seen=set()
 for k in keys:
  v=(k[1],k[0],k[2])
  if k not in seen and v not in seen:pair.append((k,v));seen|={k,v}
 rng.shuffle(pair)
 def samples(ps):
  X=[];B=[];D=[];labels=[]
  for pair in ps:
   for k in pair:
    frame=enc.encode(tuple(codes[i] for i in k));base=signed_unit(codes[list(sorted(k))].sum(0)).astype(np.float32);f=p.project(frame.current,mode='balanced',active=frame.active,budget=32).values;flat=p.project(frame.current,mode='flat',active=frame.active,budget=32).values;dose=min(.25*float(np.linalg.norm(base.astype(float))),.49*float(np.linalg.norm(f.astype(float))),.49*float(np.linalg.norm(flat.astype(float))))
    if dose<=1e-10:raise RuntimeError('invalid dose')
    X.append(f);B.append(base);D.append(dose);labels.append(k)
  dose=np.repeat(np.min(np.array(D).reshape(-1,2),axis=1),2) # equal across both role swaps
  return np.stack(X).astype(float),np.stack(B).astype(float),dose,np.array(labels)
 return tree,mask,samples(pair[:48]),samples(pair[48:80]),samples(pair[80:112])

def projected(x,d,m,w):
 z=x*m;n=np.linalg.norm(z,axis=1);assert np.all(n>0);q=z*d[:,None]/n[:,None];r=q@w.T
 # d r / d multiplier, exact continuous normalized correction Jacobian.
 j=(d/n)[:,None,None]*(w[None,:,:]*x[:,None,:])-((d/n**3)[:,None,None]*(z@w.T)[:,:,None]*(z*x)[:,None,:]);return q,r,j

def train(X,D,w,seed):
 rng=np.random.default_rng(seed);arms={'frozen':np.ones(64),'contrast':np.ones(64),'energy':np.ones(64),'shuffled':np.ones(64),'random':np.ones(64)};history={m:[] for m in arms};n=len(X)
 for t in range(STEPS):
  ids=rng.choice(n//2,8,replace=False);indices=np.column_stack([2*ids,2*ids+1]).ravel();x=X[indices];d=D[indices];perm=rng.permutation(len(ids))
  for mode,m in list(arms.items()):
   if mode=='frozen':continue
   q,r,j=projected(x,d,m,w)
   if mode=='contrast':v=r[::2]-r[1::2];jac=j[::2]-j[1::2];g=2*np.einsum('nk,nkd->d',v,jac)/len(v)
   elif mode=='energy':g=2*np.einsum('nk,nkd->d',r,j)/len(r)
   elif mode=='shuffled':v=r[::2]-r[1::2][perm];jac=j[::2]-j[1::2][perm];g=2*np.einsum('nk,nkd->d',v,jac)/len(v)
   else:g=rng.normal(size=64)
   keep=np.argsort(abs(g),kind='stable')[-TOP:];v=np.zeros(64);v[keep]=g[keep];norm=np.linalg.norm(v)
   if norm<1e-12:raise RuntimeError('empty update')
   delta=STEP*v/norm;new=m+delta
   if np.any((new<.5)|(new>1.5)):raise RuntimeError('trust cap');
   arms[mode]=new;history[mode].append(dict(delta=float(np.linalg.norm(new-m)),support=int(np.count_nonzero(new-m))))
 return arms,history

def materialize(x,b,d,m,w):
 y,r,j=projected(x,d,m,w);out=(b.astype(np.float32)+y.astype(np.float32)).astype(np.float32);actual=(out-b.astype(np.float32)).astype(float);err=float(np.max(abs(np.linalg.norm(actual,axis=1)-d)));return out,err

def evaluate(tree,mode,m,fit,held,seed):
 X,B,D,Y=fit;U,V,F,K=held;w=tree.w_syn.numpy().astype(float);xf,e0=materialize(X,B,D,m,w);xh,e=materialize(U,V,F,m,w);rf=xf.astype(float)@w.T;rh=xh.astype(float)@w.T
 pred=[]
 for b in range(3):
  x=rf[:,b];z=rh[:,b];classes=np.unique(Y[:,b]);centers=np.array([x[Y[:,b]==c].mean() for c in classes]);pred.append(classes[np.argmin((z[:,None]-centers[None,:])**2,axis=1)])
 pp=np.stack(pred,1);pairs=np.linalg.norm(rh[::2]-rh[1::2],axis=1)
 t=copy.deepcopy(tree);pool=USNeuronPool(t.n,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False));pool.reset_state(len(xh));mesh=CorticalSynapticMesh(1,t.n,seed=seed+37);z=torch.zeros(len(xh),t.n);s=z;Xh=torch.from_numpy(xh);raw=[];em=[];ma=[];plateaus=0
 start=time.perf_counter_ns()
 with torch.no_grad():
  for i in range(T):
   g=t.step(Xh,s,apical_potential=pool.v_a);o=pool.step(g,z,z);s=o.s;f=mesh.integrate(s[None],torch.ones(1),None,i);em.append(s.clone());ma.append(f.activity.clone());raw.append(g.clone());plateaus+=int(t._last_on.sum())
 raw,em,ma=(torch.stack(v,1) for v in (raw,em,ma));diff=lambda q:(q[::2]-q[1::2]).flatten(1).norm(dim=1)
 return dict(probe_correct=int((pp==K).sum()),probe_n=int(K.size),raw_mean_pair_l2=float(pairs.mean()),raw_distinct_pairs=int((pairs>1e-7).sum()),pairs=len(pairs),drive_pair_distinct=int((diff(raw)>1e-7).sum()),spike_pair_distinct=int((diff(em)>0).sum()),mesh_pair_distinct=int((diff(ma)>1e-7).sum()),emitted=int(em.sum()),plateaus=plateaus,max_realized_dose_error=max(e,e0),component_sample_ticks=len(xh)*T,wall_ms=(time.perf_counter_ns()-start)/1e6)

def run(seeds):
 out=[]
 for seed in seeds:
  tree,mask,fit,cal,held=make(seed);w=tree.w_syn.numpy().astype(float);# Learn only FIT pair correspondence; targets y used solely for diagnostic probes.
  arms,h=train(fit[0],fit[2],w,seed+71);r={};minimum=min(np.linalg.norm(m-1) for k,m in arms.items() if k!='frozen')
  for k,m in arms.items():
   delta=float(np.linalg.norm(m-1));matched=m if k=='frozen' else 1+(m-1)*minimum/delta
   r[k]=dict(delta=delta,matched_final_delta=float(np.linalg.norm(matched-1)),updates=h[k],cal=evaluate(tree,k,m,fit,cal,seed),held=evaluate(tree,k,m,fit,held,seed),matched_held=evaluate(tree,k,matched,fit,held,seed))
  out.append(dict(seed=seed,arms=r))
 return dict(records=out,scope='actual AGN source and ContactProjector, paired synthetic role sources, actual isolated DendriticTree/USNeuronPool/MESH, normalized correction; learned candidate offline branch-local multipliers, no AGD settlement or Flat/semantic acquisition')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[18101,18107,18121,18127]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(run(a.seeds),indent=2,allow_nan=False))
