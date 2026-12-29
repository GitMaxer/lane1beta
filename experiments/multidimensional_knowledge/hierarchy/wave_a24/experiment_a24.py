"""A24 context-qualified dependency retrieval, synthetic no hidden context input."""
import argparse,hashlib,json,sys,resource,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans
p=Path(__file__).resolve().parents[1]/'wave_a23'/'experiment_a23.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='6133223e84ed1d230566727eb759aa14be518dbd873f97bbeeca02feca7c0029';sys.path.insert(0,str(p.parent))
from experiment_a23 import world,K,OLD,D,A,B,aug,stats,weight,counts,pair_probs,from_joint,pair_joint,Ledger,Endpoint,add_query
SEEDS=(557,563);R=12

def region_fit(xa,seed):
 km=MiniBatchKMeans(n_clusters=R,batch_size=512,n_init=1,max_iter=100,random_state=seed).fit(xa);r=km.predict(xa);dist=np.sum((xa-km.cluster_centers_[r])**2,1);cut=np.array([np.quantile(dist[r==j],.99)for j in range(R)]);return km,cut

def regions(km,cut,x):
 r=km.predict(x);d=np.sum((x-km.cluster_centers_[r])**2,1);return r,d<=cut[r]
def context_counts(o,r):
 C=[]
 for j in range(0,6,2):
  m=(o[:,j]>=0)&(o[:,j+1]>=0);z=np.zeros((R,K[j],K[j+1]),np.int64);np.add.at(z,(r[m],o[m,j],o[m,j+1]),1);C.append(z)
 return C

def update_context(C,r,i,j,old,new):
 k=j//2
 if np.all(old>=0):C[k][r[i],old[0],old[1]]-=1
 if np.all(new>=0):C[k][r[i],new[0],new[1]]+=1

def reliability(A,B):
 n=A.sum(2);m=B.sum(2);p=(A+1)/(A+1).sum(2,keepdims=True);q=(B+1)/(B+1).sum(2,keepdims=True);tv=.5*np.abs(p-q).sum(2);ok=(n>=20)&(m>=20)&(n+m>=64)&(p.argmax(2)==q.argmax(2))&(tv<=.2);s=np.minimum(n,m);rel=np.where(ok,s/(s+32)*(1-tv),0);C=A+B;p=(C+1)/(C+1).sum(2,keepdims=True);marg=(C.sum(1)+C.shape[1]);marg=marg/marg.sum(1,keepdims=True);factor=np.clip(p/marg[:,None,:],.25,4)**(.5*rel[:,:,None]);return rel,factor

def contextual(flat,A,B,r,inside,gate=None):
 J=[];avail=[];reld=[]
 for k,z in enumerate(flat):
  rel,f=reliability(A[k],B[k]);par=z.sum(2).argmax(1);ri=rel[r,par];a=inside&(ri>0);
  if gate is not None:a&=gate[k,r]
  q=z.copy();q[a]*=f[r[a]];q/=q.sum((1,2),keepdims=True);J.append(q);avail.append(a);reld.append(ri)
 return J,np.column_stack(avail),np.column_stack(reld)
def qualify(flat,ctx,avail,r,y,C):
 p,_=from_joint(flat);q,_=from_joint(ctx);gate=np.zeros((3,R),bool);records=[]
 for k in range(3):
  okp=np.all(p[:,2*k:2*k+2]==y[:,2*k:2*k+2],1);okq=np.all(q[:,2*k:2*k+2]==y[:,2*k:2*k+2],1);change=np.any(p[:,2*k:2*k+2]!=q[:,2*k:2*k+2],1);unknown=C[k][y[:,2*k],y[:,2*k+1]]==0
  for j in range(R):
   m=(r==j)&avail[:,k];n=int(m.sum());ch=int(np.sum(m&change));benef=int(np.sum(m&okq))-int(np.sum(m&okp));uk=m&unknown;gainuk=int(np.sum(uk&okq))-int(np.sum(uk&okp));g=n>=64 and ch>=8 and benef>=2 and (uk.sum()<10 or gainuk>=0);gate[k,j]=g;records.append(dict(pair=k,region=j,n=n,changed=ch,gain=benef,unknown_n=int(uk.sum()),unknown_gain=gainuk,enabled=bool(g)))
 return gate,records

def permit(J,A,B,r,inside):
 p,_=from_joint(J);return np.column_stack([inside&(A[k][r,p[:,2*k],p[:,2*k+1]]>0)&(B[k][r,p[:,2*k],p[:,2*k+1]]>0)for k in range(3)])
def calibrate(J,y,C,permit):
 p,conf=from_joint(J);cuts=[];meta=[]
 for k in range(3):
  kn=C[k][y[:,2*k],y[:,2*k+1]]>0;uk=~kn;eligible=(C[k][p[:,2*k],p[:,2*k+1]]>0)&permit[:,k];true=np.all(p[:,2*k:2*k+2]==y[:,2*k:2*k+2],1)
  if not uk.any()or not kn.any():cuts.append(np.inf);meta.append(dict(known=int(kn.sum()),unknown=int(uk.sum()),assessed=False));continue
  best=None
  for t in np.r_[-np.inf,np.unique(np.quantile(conf[:,k],np.linspace(0,1,101))),np.inf]:
   a=eligible&(conf[:,k]>=t);fa=float(np.mean(a[uk]));good=int(np.sum(a&kn&true));key=(fa<=.15,good if fa<=.15 else -fa,-fa,float(t))
   if best is None or key>best[0]:best=(key,float(t),fa)
  cuts.append(best[1]);meta.append(dict(known=int(kn.sum()),unknown=int(uk.sum()),assessed=True,val_fa=best[2]))
 return cuts,meta

def measure(J,y,C,cuts,permit,admit,rel):
 p,conf=from_joint(J);corr=p==y;unknown=[];accept=[];partial=[]
 for k in range(3):
  uk=C[k][y[:,2*k],y[:,2*k+1]]==0;a=(C[k][p[:,2*k],p[:,2*k+1]]>0)&permit[:,k]&(conf[:,k]>=cuts[k]);unknown.append(uk);accept.append(a);partial.append(corr[:,2*k]&~a)
 u=np.column_stack(unknown);a=np.column_stack(accept);pa=np.column_stack(partial);new=y==np.array(OLD);paircorr=corr.reshape(len(y),3,2).all(2);kn=~u
 return dict(axis_acc=float(corr.mean()),pair_acc=float(paircorr.mean()),exact_tuple=float(corr.all(1).mean()),new_recall=float(corr[new].mean())if new.any()else None,unknown_pairs=int(u.sum()),unknown_pair_false_accept=float(np.mean(a[u]))if u.any()else None,unknown_parent_correct_refusal=float(np.mean(pa[u]))if u.any()else None,known_accept=float(np.mean(a[kn]))if kn.any()else None,known_correct_accept=float(np.mean((a&paircorr)[kn]))if kn.any()else None,dependency_applied=float(admit.mean()),reliability_mean=float(rel.mean())),corr

def evaluate(x,o,W,C,CA,CB,xv,yv,rv,iv,xt,yt,rt,it):
 fv,_=pair_probs(W,C,xv,False);ft,_=pair_probs(W,C,xt,False);cv,av,lv=contextual(fv,CA,CB,rv,iv);ct,at,lt=contextual(ft,CA,CB,rt,it);gate,rec=qualify(fv,cv,av,rv,yv,C);sv,asv,lsv=contextual(fv,CA,CB,rv,iv,gate);st,ast,lst=contextual(ft,CA,CB,rt,it,gate);gv,_=pair_probs(W,C,xv,True);gt,_=pair_probs(W,C,xt,True);pv,s=pair_joint(x,o,xv);pt,_=pair_joint(x,o,xt);onev=np.ones((len(xv),3),bool);onet=np.ones((len(xt),3),bool);zero=np.zeros((len(xt),3));out={};corr={}
 for name,V,T,Pv,Pt,a,l in [('flat',fv,ft,onev,onet,zero,zero),('always',gv,gt,onev,onet,onet,zero),('context',cv,ct,onev,onet,at,lt),('selective',sv,st,permit(sv,CA,CB,rv,iv),permit(st,CA,CB,rt,it),ast,lst),('pair_joint',pv,pt,onev,onet,zero,zero)]:
  cuts,meta=calibrate(V,yv,C,Pv);z={}
  for key,sl in [('old',slice(0,2000)),('hidden_shift',slice(2000,4000)),('heldout_edge',slice(4000,6000)),('new',slice(6000,8000))]:z[key],co=measure([j[sl]for j in T],yt[sl],C,cuts,Pt[sl],a[sl],l[sl]);corr[(name,key)]=co
  out[name]=dict(regions=z,calibration=meta)
 return out,corr,dict(gates=int(gate.sum()),gate_records=rec,context_rows_qualified=[int(np.sum(reliability(a,b)[0]>0))for a,b in zip(CA,CB)],source_in_distribution=float(it.mean()),pair_complete=s)

def choose(policy,x,o,ids,j,W,C,CA,CB,r,rng,n):
 if policy=='random':return rng.permutation(ids)[:n]
 k=j//2;other=j^1;ids=ids[o[ids,other]>=0];
 if not len(ids):return ids
 p=softmax(aug(x[ids])@W[j],axis=1);local=(CA[k]+CB[k]);glob=C[k]
 if j%2==0:local=local.transpose(0,2,1);glob=glob.T
 l=local[r[ids],o[ids,other]];g=glob[o[ids,other]];lp=(l+1)/(l+1).sum(1,keepdims=True);gp=(g+1)/(g+1).sum(1,keepdims=True);rar=np.sum(p/np.sqrt(l+1),1);tv=.5*np.abs(lp-gp).sum(1);score=.5*rankdata(rar)/len(ids)+.5*rankdata(tv)/len(ids);return ids[np.argsort(-score,kind='stable')[:n]]

def run(seed):
 xa,oa,xb,ob,yb,xv,yv,xt,yt=world(seed);t=time.perf_counter();km,cut=region_fit(xa,seed);ra,ia=regions(km,cut,xa);rb,ib=regions(km,cut,xb);rv,iv=regions(km,cut,xv);rt,it=regions(km,cut,xt);geom=time.perf_counter()-t;rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j,k in enumerate(K):
  ii=rng.permutation(np.flatnonzero((ob[:,j]>=0)&(ob[:,j]<OLD[j])))[:128]
  for i in ii[:64]:v=int(ob[i,j]);bad=(v+1)%k;wrong[i,j]=bad;events.append((int(i),j,bad,v))
  for i in ii[64:]:events.append((int(i),j,int(ob[i,j]),-1))
 G,b=stats(xa,oa);C=counts(oa);CA=context_counts(oa,ra);CB=context_counts(wrong,rb);L=Ledger(xb,wrong,G,b,C);L.append();negative=0
 try:L.append()
 except ValueError:negative+=1
 for n_event,(i,j,e,n)in enumerate(events):
  k=j//2;old=L.o[i,2*k:2*k+2].copy();other=[a.tobytes()for m,a in enumerate(CB)if m!=k];L.change(A+i,j,e,xb[i],n);update_context(CB,rb,i,j,old,L.o[i,2*k:2*k+2]);assert other==[a.tobytes()for m,a in enumerate(CB)if m!=k]
  if n_event==0:
   for args in [(A+i,j,e,xb[i],n),(A-1,j,e,xb[i],n),(A+i,j,n,xb[i]+1,e)]:
    try:L.change(*args)
    except ValueError:negative+=1
 mi,mj=map(int,np.argwhere(L.o<0)[0]);
 try:L.change(A+mi,mj,-1,xb[mi],0)
 except ValueError:negative+=1
 assert negative==5 and all(np.array_equal(a,b)for a,b in zip(CB,context_counts(L.o,rb)))and all(np.sum(L.o[:,j]==OLD[j])==16 for j in range(6));W=[weight(g,b)for g,b in zip(L.G,L.b)];both=np.r_[xa,xb];labels=np.r_[oa,L.o];initial,corr,meta=evaluate(both,labels,W,L.C,CA,CB,xv,yv,rv,iv,xt,yt,rt,it);rng=np.random.default_rng(seed+3000);pool=[np.sort(rng.permutation(np.flatnonzero(L.o[:,j]<0))[:1024])for j in range(6)];results={}
 for policy in ('random','context_query'):
  t=time.perf_counter();G=[x.copy()for x in L.G];b=[x.copy()for x in L.b];C=[x.copy()for x in L.C];w=[x.copy()for x in W];o=L.o.copy();Bctx=[x.copy()for x in CB];E=Endpoint(yb,o);r=np.random.default_rng(seed+4000);paired=new=0
  for wave in range(4):
   for j in range(6):
    ids=pool[j][o[pool[j],j]<0];q=choose(policy,xb,o,ids,j,w,C,CA,Bctx,rb,r,16);v=E.reveal(q,j);new+=int(np.sum(v==OLD[j]));paired+=add_query(G,b,C,o,xb,q,j,v);k=j//2;m=(o[q,2*k]>=0)&(o[q,2*k+1]>=0);z=q[m];np.add.at(Bctx[k],(rb[z],o[z,2*k],o[z,2*k+1]),1);w[j]=weight(G[j],b[j])
  wall=time.perf_counter()-t;final=np.r_[oa,o];assert all(np.array_equal(a,b)for a,b in zip(Bctx,context_counts(o,rb)))and all(np.array_equal(a,b)for a,b in zip(C,counts(final)));g2,b2=stats(both,final);delta=max(float(np.max(np.abs(a-b)))for a,b in zip([weight(g,b)for g,b in zip(g2,b2)],w));assert delta<1e-8;out,after,m=evaluate(both,final,w,C,CA,Bctx,xv,yv,rv,iv,xt,yt,rt,it)
  for name in out:
   for region in out[name]['regions']:
    a=corr[(name,region)];z=after[(name,region)];out[name]['regions'][region]['old_anchor']=int(a.sum());out[name]['regions'][region]['old_retained']=int(np.sum(a&z))
  results[policy]=dict(used=E.used,paired=paired,new=new,selection_update_s=wall,replay_weight_delta=delta,metadata=m,models=out)
 return dict(seed=seed,geometry_fit_s=geom,initial=initial,initial_meta=meta,final=results,context_stats_bytes=sum(v.nbytes for v in CA+CB),geometry_bytes=km.cluster_centers_.nbytes+cut.nbytes,ledger_horizon=L.horizon(),corrected=384,retracted=384,negative_controls=negative,all_context_counts_replay_exact=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();rows=[]
 for s in SEEDS:
  q=run(s);rows.append(q);print(s,'gates',q['initial_meta']['gates'],{k:(round(v['regions']['heldout_edge']['pair_acc'],4),round(v['regions']['heldout_edge']['unknown_pair_false_accept'],4))for k,v in q['initial'].items()}, {k:(v['used'],v['paired'],v['new'],v['metadata']['gates'])for k,v in q['final'].items()},flush=True)
 a.out.write_text(json.dumps(dict(synthetic=True,sources_per_seed=60000,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
