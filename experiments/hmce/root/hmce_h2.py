#!/usr/bin/env python3
"""HMCE H2: sparse block-chart discovery with independent contextual qualification."""
import argparse,hashlib,json,math,os,time
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
SEEDS=(4801,4813,4829); D=64; B=8; C=3; K=8; RIDGE=.02
WORLDS=('local','sparse_context','dense','random')
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(seed,stream):return np.random.default_rng(np.random.SeedSequence([seed,stream]))
def orth(g,n):
 q,r=np.linalg.qr(g.normal(size=(n,n)));return (q*np.where(np.diag(r)<0,-1.,1.)).astype(np.float32)
def blockdiag(g):
 w=np.zeros((D,D),np.float32)
 for i in range(K):w[i*B:(i+1)*B,i*B:(i+1)*B]=orth(g,B)
 return w
def worlds(seed,kind):
 g=rng(seed,10); ws=[]; edges=[]; shared=blockdiag(g)
 for c in range(C):
  w=shared.copy(); es=[]
  if kind=='sparse_context':
   for j in range(K):
    i=(j+1+2*c)%K; assert i!=j
    w[i*B:(i+1)*B,j*B:(j+1)*B]=.55*orth(g,B);es.append((i,j))
  elif kind=='dense':w=orth(g,D)
  elif kind=='random':w=np.zeros_like(shared)
  ws.append(w);edges.append(es)
 return np.stack(ws),edges
def data(seed,kind):
 w,edges=worlds(seed,kind); parts=[]
 for split,n in enumerate((40,20,40)):
  x=[];y=[];cs=[];groups=[]
  for c in range(C):
   g=rng(seed,100+10*split+c);z=g.normal(size=(n,1,D)).astype(np.float32)*.65+g.normal(size=(n,10,D)).astype(np.float32)*.75
   xx=z.reshape(-1,D); yy=xx@w[c]+.03*g.normal(size=xx.shape).astype(np.float32) if kind!='random' else g.normal(size=xx.shape).astype(np.float32)
   x.append(xx);y.append(yy);cs.extend([c]*len(xx));groups.extend([f'{split}/{c}/{j}' for j in range(n)for _ in range(10)])
  parts.append((np.concatenate(x),np.concatenate(y),np.array(cs),tuple(groups)))
 assert not any(set(parts[a][3])&set(parts[b][3]) for a in range(3)for b in range(a))
 return parts,w,edges
def ridge_fit(X,Y):
 x=np.asarray(X,dtype=np.float64);y=np.asarray(Y,dtype=np.float64);return np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]),x.T@y).astype(np.float32)
def fit_one(x,y,mode,seed,ctx):
 if mode=='dense':return ridge_fit(x,y),[(i,j)for j in range(K)for i in range(K)]
 w=np.zeros((D,D),np.float32);edges=[];g=rng(seed,500+ctx)
 for j in range(K):
  z=slice(j*B,(j+1)*B);source=[j]
  if mode=='adaptive':
   # TRAIN-only residual. Compare additional block fits using same source rows.
   base=x[:,z]@ridge_fit(x[:,z],y[:,z]);r=y[:,z]-base
   candidates=[]
   for i in range(K):
    if i==j:continue
    sl=slice(i*B,(i+1)*B);pred=x[:,sl]@ridge_fit(x[:,sl],r)
    reduction=float((r.astype(np.float64)**2).sum()-((r-pred).astype(np.float64)**2).sum());candidates.append((reduction,-i))
   source.append(-max(candidates)[1])
  elif mode=='random':source.append(int(g.choice([i for i in range(K)if i!=j])))
  elif mode!='block':raise ValueError(mode)
  xx=np.concatenate([x[:,i*B:(i+1)*B]for i in source],axis=1);f=ridge_fit(xx,y[:,z])
  for k,i in enumerate(source):w[i*B:(i+1)*B,z]=f[k*B:(k+1)*B];edges.append((i,j))
 return w,edges
def fit_chart(x,y,ctx,mode,scoped,seed):
 charts=[];edges=[]
 for c in range(C if scoped else 1):
  mask=ctx==c if scoped else np.ones(len(x),bool);w,ee=fit_one(x[mask],y[mask],mode,seed,c);charts.append(w);edges.append(ee)
 return np.stack(charts),edges
def predict(charts,x,ctx):
 if np.any((ctx<0)|(ctx>=C)):raise ValueError('unknown context: no chart authority')
 return x@charts[0] if len(charts)==1 else np.einsum('bi,bij->bj',x,charts[ctx],optimize=True)
def metrics(pred,y,c):
 e=(pred-y).astype(np.float64)**2;return {'rmse':float(np.sqrt(e.mean())),'per_context':[float(np.sqrt(e[c==i].mean()))for i in range(C)],'per_block':np.sqrt(e.reshape(-1,K,B).mean(axis=(0,2))).tolist()}
def evaluate(seed,kind):
 parts,truth,truth_edges=data(seed,kind);(x,y,c,_),(cx,cy,cc,_),(tx,ty,tc,_)=parts
 candidates={};dense_chart,_=fit_chart(x,y,c,'dense',True,seed);dense_cal=metrics(predict(dense_chart,cx,cc),cy,cc)['rmse']
 for mode in ('block','random','adaptive','dense'):
  for scoped in (False,True):
   key=mode+('_context'if scoped else '_global');w,edges=fit_chart(x,y,c,mode,scoped,seed)
   cal=metrics(predict(w,cx,cc),cy,cc);ok=cal['rmse']<=.12 and cal['rmse']<=1.2*dense_cal and max(cal['per_context'])<=.15
   params=sum(len(z)*B*B for z in edges);mask_ok=True;cross=[]
   for matrix,ee in zip(w,edges):
    e=set(ee);mask_ok &= all(np.count_nonzero(matrix[i*B:(i+1)*B,j*B:(j+1)*B])==0 for i in range(K)for j in range(K)if (i,j)not in e)
    cross.append([sum(i==source and i!=j for i,j in ee)for source in range(K)])
   assert mask_ok
   if kind=='sparse_context' and scoped:edge_hits=sum(len(set(es)&set(t))for es,t in zip(edges,truth_edges));edge_total=sum(map(len,truth_edges))
   else:edge_hits=edge_total=None
   candidates[key]={'cal':cal,'qualified':bool(ok),'parameters':params,'weight_bytes':4*params,'edge_index_bytes':2*sum(map(len,edges)),'route_count':len(w),'chart_sha':sha(w),'nonedge_exact_zero':bool(mask_ok),'per_input_cross_blocks':cross,'truth_edge_hits':edge_hits,'truth_edge_total':edge_total,'test':metrics(predict(w,tx,tc),ty,tc)}
 selected=min((k for k in candidates if candidates[k]['qualified']),key=lambda k:(candidates[k]['parameters'],k),default=None)
 if selected is not None:assert candidates[selected]['qualified']
 if kind=='random':assert selected is None
 try:predict(dense_chart,tx[:1],np.array([-1]));raise AssertionError('unknown accepted')
 except ValueError:pass
 return {'seed':seed,'world':kind,'fit_rows':len(x),'cal_rows':len(cx),'test_rows':len(tx),'fit_sha':sha(x),'cal_sha':sha(cx),'test_sha':sha(tx),'dense_cal_rmse':dense_cal,'selected_on_cal':selected,'selected_test':None if selected is None else candidates[selected]['test'],'unknown_context_refused':True,'candidates':candidates}
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();start=time.perf_counter();result={'protocol':'HMCE-H2-20261230-v1','seeds':list(SEEDS),'worlds':list(WORLDS),'source_groups_disjoint':True,'latent_dim':D,'block_width':B,'new_native_training':False,'release_permitted':False,'rows':[]}
 for s in SEEDS:
  for w in WORLDS:
   r=evaluate(s,w);result['rows'].append(r);print(s,w,r['selected_on_cal'],None if r['selected_test']is None else round(r['selected_test']['rmse'],5),flush=True)
 result['wall_s']=time.perf_counter()-start
 with open(a.out,'x')as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
if __name__=='__main__':main()
