"""A19 synthetic balanced incremental heads, exact observed statistics and bounded anchors."""
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
p=Path(__file__).resolve().parents[1]/'wave_a18'/'experiment_a18.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='506532474320e9776676309316b91254b40cac56f40c035078a1104c6e97234a'
sys.path.insert(0,str(p.parent))
from experiment_a18 import world,stats,solve,Ledger,probs,known_products,report_arm,logistic,logistic_probs,AX,D,A,B,CAL,TEST,OLD,NEW
SEEDS=(491,499);ANCHOR=128

def lda_weights(G,b,empirical=False,diagonal=False):
 out=[]
 for g,v in zip(G,b):
  counts=v[-1];assert np.isfinite(counts).all()and np.all(counts>0);means=v[:-1]/counts;N=counts.sum();s=v[:-1];
  if diagonal:
   within=(g[:-1]-np.sum(s*means,axis=1))/N;within=np.maximum(within,0);cov=.9*within+.1*within.mean()+1e-8;w=means/cov[:,None]
  else:
   within=(g[:-1,:-1]-s@means.T)/N;within=(within+within.T)*.5;cov=.9*within+np.eye(len(within))*(.1*np.trace(within)/len(within)+1e-8);w=np.linalg.solve(cov,means)
  bias=-.5*np.sum(means*w,axis=0)+(np.log(counts/N)if empirical else 0);out.append(np.vstack((w,bias)))
 return out

def anchor_store(x,obs,seed):
 rng=np.random.default_rng(seed);records=[]
 for j in range(AX):
  ids=np.concatenate([rng.permutation(np.flatnonzero(obs[:,j]==k))[:ANCHOR]for k in range(OLD)]).astype(np.int64);xx=x[ids].copy();labels=obs[ids,j].copy();ids=ids.copy();assert np.array_equal(xx,x[ids])and np.array_equal(labels,obs[ids,j])and len(np.unique(ids))==len(ids);xx.flags.writeable=False;labels.flags.writeable=False;ids.flags.writeable=False;records.append((xx,labels,ids))
 return records

def replay_logistic(x,obs,anchors=None):
 models=[];size=0
 for j in range(AX):
  m=obs[:,j]>=0;xx=x[m];yy=obs[m,j];
  if anchors is not None:ax,ay,_=anchors[j];xx=np.r_[ax,xx];yy=np.r_[ay,yy]
  assert len(np.unique(yy))==NEW;fit=LogisticRegression(C=1,class_weight='balanced',max_iter=100,solver='lbfgs').fit(xx,yy);models.append(fit);size+=fit.coef_.nbytes+fit.intercept_.nbytes+fit.classes_.nbytes
 return models,size

def calibrate_new(P,y):
 cuts=[];meta=[]
 for j,p in enumerate(P):
  assert p.shape[1]==NEW;old=y[:,j]!=OLD;new=~old;mar=p[:,OLD]-p[:,:OLD].max(axis=1);win=p.argmax(axis=1)==OLD
  if not old.any()or not new.any():cuts.append(np.inf);meta.append(dict(old=int(old.sum()),new=int(new.sum()),assessed=False,threshold=None,val_old_false_new=None,val_new_recall=None));continue
  cand=np.r_[0,np.unique(np.maximum(0,np.quantile(mar,np.linspace(0,1,101)))),np.inf];best=None
  for t in cand:
   a=win&(mar>=t);fa=float(np.mean(a[old]));rec=float(np.mean(a[new]));key=(fa<=.05,rec if fa<=.05 else -fa,-fa,float(t))
   if best is None or key>best[0]:best=(key,float(t),fa,rec)
  cuts.append(best[1]);meta.append(dict(old=int(old.sum()),new=int(new.sum()),assessed=True,threshold=None if not np.isfinite(best[1])else best[1],val_old_false_new=best[2],val_new_recall=best[3]))
 return cuts,meta

def apply_new(P,cuts):
 out=[]
 for p,t in zip(P,cuts):
  a=p.copy();mar=p[:,OLD]-p[:,:OLD].max(axis=1);block=(p.argmax(axis=1)==OLD)&(mar<t);a[block,OLD]=0;den=a[block,:OLD].sum(axis=1);assert np.all(den>0);a[block,:OLD]/=den[:,None];out.append(a)
 return out

def false_new(P,y):
 p=np.column_stack([a.argmax(axis=1)for a in P]);m=y!=OLD;return float(np.mean((p==OLD)[m]))

def size(W):return sum(w.nbytes for w in W)
def statsize(G,b):return sum(w.nbytes for w in G+b)

def arm(before,after,cal0,cal1,yv,yt,kp0,kp1,bytes0,bytes1,st0,st1):
 raw=report_arm(before,after,cal0,cal1,yv,yt,kp0,kp1,bytes0,bytes1,st0,st1);cuts,meta=calibrate_new(cal1,yv);aft=apply_new(after,cuts);cv=apply_new(cal1,cuts);qualified=report_arm(before,aft,cal0,cv,yv,yt,kp0,kp1,bytes0,bytes1,st0,st1)
 for o,P in [(raw,after),(qualified,aft)]:
  for name,sl in [('old_clean',slice(0,4000)),('old_shift',slice(4000,6000)),('heldout_combo',slice(6000,9000)),('new_label',slice(9000,12000))]:o['regions'][name]['after']['false_new']=false_new([p[sl]for p in P],yt[sl])
 return dict(raw=raw,calibrated=qualified,new_calibration=meta)

def run(seed):
 start=time.perf_counter();xa,oa,xb,ob,xv,yv,xt,yt,prov=world(seed);rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j in range(AX):
  ii=rng.permutation(np.flatnonzero(ob[:,j]>=0))[:256];assert len(ii)==256
  for i in ii[:128]:t=int(ob[i,j]);bad=(t+1)%NEW;wrong[i,j]=bad;events.append((int(i),j,bad,t))
  for i in ii[128:]:events.append((int(i),j,int(ob[i,j]),-1))
 t=time.perf_counter();G,b=stats(xa,oa,OLD);Wa=solve(G,b);init=time.perf_counter()-t;t=time.perf_counter();L=Ledger(xb,A,wrong,G,b);L.append_batch(L.uid);negative=0
 try:L.append_batch(L.uid)
 except ValueError:negative+=1
 i,j,e,n=events[0];g0=L.G[j].copy();other=[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];L.change(A+i,j,e,xb[i],n);assert np.array_equal(g0,L.G[j])and other==[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j]
 for args in [(A+i,j,e,xb[i],n),(A-1,j,e,xb[i],n),(A+i,j,n,xb[i]+1,e)]:
  try:L.change(*args)
  except ValueError:negative+=1
 mi,mj=map(int,np.argwhere(L.labels<0)[0]);
 try:L.change(A+mi,mj,-1,xb[mi],0)
 except ValueError:negative+=1
 assert negative==5
 for i,j,e,n in events[1:]:L.change(A+i,j,e,xb[i],n)
 Wb=solve(L.G,L.b);local=time.perf_counter()-t;final=L.labels.copy();expected=ob.copy()
 for i,j,e,n in events:expected[i,j]=n
 assert np.array_equal(final,expected);assert all(w.shape[1]==OLD for w in Wa)and all(w.shape[1]==NEW for w in Wb)
 # Candidate source-only LDA calculations before independent replay.
 times={};heads={}
 for mode in ('balanced_lda','empirical_lda'):
  t=time.perf_counter();a=lda_weights(G,b,empirical=mode=='empirical_lda');z=lda_weights(L.G,L.b,empirical=mode=='empirical_lda');times[mode+'_heads_s']=time.perf_counter()-t;heads[mode]=(a,z,statsize(G,b),statsize(L.G,L.b))
 t=time.perf_counter();anchors=anchor_store(xa,oa,seed+2000);anchor_build=time.perf_counter()-t;anchor_bytes=sum(a.nbytes+y.nbytes+i.nbytes for a,y,i in anchors);anchor_count=sum(len(i)for _,_,i in anchors);unique_anchors=len(np.unique(np.concatenate([i for _,_,i in anchors])));t=time.perf_counter();ma,sa=logistic(xa,oa,OLD);times['logistic_A_fit_s']=time.perf_counter()-t
 t=time.perf_counter();m_anchor,s_anchor=replay_logistic(xb,final,anchors);times['anchor_B_refit_s']=time.perf_counter()-t;t=time.perf_counter();m_b,s_b=replay_logistic(xb,final);times['B_only_refit_s']=time.perf_counter()-t
 # Independent full comparator. No candidate consumes this replay.
 t=time.perf_counter();both=np.r_[xa,xb];labels=np.r_[oa,final];RG,Rb=stats(both,labels,NEW);RW=solve(RG,Rb);replay=time.perf_counter()-t;wg=max(float(np.max(np.abs(a-b)))for a,b in zip(Wb,RW));assert wg<1e-8
 ar=np.column_stack((xt,np.ones(len(xt))));ldamax=0.;flip=0
 exact_lda=lda_weights(RG,Rb)
 for a,z in zip(heads['balanced_lda'][1],exact_lda):
  p=ar@a;q=ar@z;ldamax=max(ldamax,float(np.max(np.abs(p-q))));flip+=int(np.sum(p.argmax(axis=1)!=q.argmax(axis=1)))
 t=time.perf_counter();dg,db=stats(xa,oa,OLD,'diag');eg,eb=stats(both,labels,NEW,'diag');heads['diag_balanced_lda']=(lda_weights(dg,db,diagonal=True),lda_weights(eg,eb,diagonal=True),statsize(dg,db),statsize(eg,eb));times['diag_lda_initial_final_fit_s']=time.perf_counter()-t
 t=time.perf_counter();mb,sb=logistic(both,labels,NEW);times['logistic_full_refit_s']=time.perf_counter()-t;kp0=known_products(oa);kp1=known_products(labels);del both,labels,RG,Rb,RW,exact_lda
 base=prov['scaler_bytes'];arms={};heads['exact_ridge']=(Wa,Wb,statsize(G,b),statsize(L.G,L.b))
 for mode,(a,z,s0,s1)in heads.items():arms[mode]=arm(probs(a,xt),probs(z,xt),probs(a,xv),probs(z,xv),yv,yt,kp0,kp1,base+size(a),base+size(z),s0,s1)
 first=logistic_probs(ma,xt);fv=logistic_probs(ma,xv)
 for mode,m,sz in [('full_logistic',mb,sb),('anchor_logistic',m_anchor,s_anchor),('B_only_logistic',m_b,s_b)]:arms[mode]=arm(first,logistic_probs(m,xt),fv,logistic_probs(m,xv),yv,yt,kp0,kp1,base+sa,base+sz,0,0)
 return dict(seed=seed,source=prov,known_products_before=len(kp0),known_products_after=len(kp1),stable_old_ids=True,ledger_horizon_bytes=L.bytes_horizon(),ledger_negative_controls=negative,untouched_head_exact=True,corrected_events=AX*128,retracted_events=AX*128,weight_replay_max_diff=wg,LDA_score_replay_max_diff=ldamax,LDA_winner_flips=flip,LDA_decisions=len(xt)*AX,initial_stats_fit_s=init,local_B_and_revision_s=local,independent_full_refit_s=replay,anchor_build_s=anchor_build,anchor_count=anchor_count,anchor_unique_uids=unique_anchors,anchor_bytes=anchor_bytes,times=times,models=arms,runtime_s=time.perf_counter()-start)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();rows=[]
 for seed in SEEDS:
  row=run(seed);rows.append(row);print(seed,{k:(round(v['raw']['regions']['new_label']['after']['new_label_recall'],4),round(v['calibrated']['regions']['new_label']['after']['new_label_recall'],4),round(v['calibrated']['regions']['old_clean']['after']['axis_accuracy'],4))for k,v in row['models'].items()},flush=True)
 a.output.write_text(json.dumps(dict(synthetic=True,source_count_per_seed=A+B+CAL+TEST,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
