"""Actual stock page sparse recurrent residual demixing; exact current source checks."""
import time,tracemalloc
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import values,_field,TOL
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.complete import _same_field
from geometry26 import *
MAX_EVENTS=64

def shapes(page):return tuple((s.key,s.mask) for s in page.slots)
def pack(page,fields):return np.concatenate([values(fields[s.key]) for s in page.slots])
def blocks(page):
 out=[];start=0
 for s in page.slots:
  end=start+4*s.mask.bit_count();out.append(np.arange(start,end));start=end
 return tuple(out)
def grouping(page):
 groups={}
 for i,s in enumerate(page.slots):groups.setdefault((s.key[1],s.key[3],s.key[4],s.key[6]),[]).append(i)
 return tuple(tuple(v) for k,v in sorted(groups.items()))
def pick(g,bs,groups):
 scores=np.array([float(g[b]@g[b]) for b in bs]);group=max(groups,key=lambda gg:(max(scores[list(gg)]),-gg[0]));return max(group,key=lambda i:(scores[i],-i))
def event(A,G,y,x0,bs,groups):
 x=x0.copy();r=y-A@x;g=A.T@r;n=0;status='cap_refusal';seen=set();trace=[];work=2*A.size
 for j in range(MAX_EVENTS+1):
  peak=float(np.max(abs(r)))
  if peak<TOL*.1:status='converged';break
  if j==MAX_EVENTS:break
  i=pick(g,bs,groups);b=bs[i];delta=g[b].copy();new=r-A[:,b]@delta
  sig=(i,tuple(np.round(delta,12)))
  if sig in seen:status='cycle_refusal';break
  seen.add(sig)
  if float(new@new)>=float(r@r)-1e-17:status='stalled_refusal';break
  x[b]+=delta;r=new;g-=G[:,b]@delta;n+=1;work+=A.shape[0]*len(b)+G.shape[0]*len(b);trace.append(i)
 return x,dict(status=status,events=n,residual=float(np.max(abs(r))),work=work,trace=trace)
def omp(A,y,x0,bs,groups):
 # Strong vectorized orthogonal block pursuit refits all selected blocks exactly.
 delta_y=y-A@x0;r=delta_y.copy();x=x0.copy();selected=[];work=A.size;n=0;status='cap_refusal'
 for j in range(MAX_EVENTS+1):
  if np.max(abs(r))<TOL*.1:status='converged';break
  if j==MAX_EVENTS:break
  g=A.T@r;work+=A.size;i=pick(g,bs,groups)
  if i in selected:status='stalled_refusal';break
  selected.append(i);cols=np.concatenate([bs[k] for k in selected]);sol=np.linalg.lstsq(A[:,cols],delta_y,rcond=1e-12)[0];r=delta_y-A[:,cols]@sol;x=x0.copy();x[cols]+=sol;work+=A.shape[0]*len(cols)**2;n+=1
 return x,dict(status=status,events=n,residual=float(np.max(abs(r))),work=work,trace=selected)
def exact(A,y):
 x,_,rank,s=np.linalg.lstsq(A,y,rcond=1e-12);return x,dict(status='exact',events=0,residual=float(np.max(abs(A@x-y))),work=A.shape[0]*A.shape[1]**2,rank=int(rank),condition=float(s[0]/s[-1]))
def dual(A,D,y):
 x=D@y;return x,dict(status='exact_cached',events=0,residual=float(np.max(abs(A@x-y))),work=2*A.size)
def source_verify(book,page,x,A,y):
 book.current();require(any(p is page for p in book.m.pages),'foreign issued page')
 if np.max(abs(A@x-y))>TOL or np.max(abs(page.vector-y))>TOL:return False
 k=0
 for s in page.slots:
  n=4*s.mask.bit_count();f=_field(s,x[k:k+n]);k+=n
  if f is None:return False
  prior=full(book.body.owner,s.key)
  if prior.evidence.status!='observed' or Slot.from_facts(s.key,prior)!=s or not _same_field(f,prior.paired):return False
 return True
def run_arm(book,page,A,G,D,y,x0,label):
 bs=blocks(page);groups=grouping(page);out=[]
 for name,fn in [('event',lambda:event(A,G,y,x0,bs,groups)),('omp',lambda:omp(A,y,x0,bs,groups)),('lstsq',lambda:exact(A,y)),('cached_dual',lambda:dual(A,D,y))]:
  t=time.perf_counter_ns();x,r=fn();ns=time.perf_counter_ns()-t;t=time.perf_counter_ns();verified=source_verify(book,page,x,A,y);verify_ns=time.perf_counter_ns()-t
  tracemalloc.start();_,rr=fn();_,heap=tracemalloc.get_traced_memory();tracemalloc.stop()
  out.append(dict(arm=name,label=label,result=r,verified=verified,ns=ns,verify_ns=verify_ns,peak=heap))
 return out

def revise(w,page,count,rng):
 # Same source event identity and groups, actual explicit prior revision from live receipt.
 chosen=[]
 for s in page.slots:
  k=s.key;c=w['contexts'].index(k[1]);p=PRED.index(k[3])
  cand=[(key,x) for key,x in w['records'].items() if key[:2]==(c,p) and (x[1] if k[4]==ROLES[k[3]][0] else x[2])==k[5]]
  require(len(cand)==1,'source event mapping');z=cand[0]
  if z[0] not in [x[0] for x in chosen]:chosen.append(z)
  if len(chosen)==count:break
 ops=[]
 for key,(eid,obj,target,bef,aft,pins) in chosen:
  c,p,j=key;new=field(rng);current=[(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==eid];require(len(current)==2,'complete source event revision')
  for pin,row in current:ops.append(Write(packet(eid,row.group,obj,PRED[p],target,bef,new,(w['tag'],w['contexts'][c],0),revision=row.revision+1),row.revision))
  w['records'][key]=(eid,obj,target,bef,new,pins)
 before=w['body']._state();change=w['body'].write(tuple(ops));require(change.status=='source_and_memory_current' and w['body']._state()[0]>before[0],'source revision failed');return tuple(x[0] for x in chosen)

def main():
 allr=[]
 for seed in SIZES:
  w=build(seed);book=Book(w);page=max(book.m.pages,key=lambda p:len(p.slots));rng=np.random.default_rng(seed+991)
  t=time.perf_counter_ns();A=page.design(book.m.seed);G=A.T@A;D=np.linalg.pinv(A,rcond=1e-12);bootstrap=time.perf_counter_ns()-t
  require(np.max(abs(D@A-np.eye(A.shape[1])))<1e-10,'current exact dual conditioning')
  out=run_arm(book,page,A,G,D,page.vector,np.zeros(A.shape[1]),'cold_actual')
  shape=shapes(page);old=pack(page,book.fields);oldbook=book;mut=[]
  for count in (1,2):
   selected=revise(w,page,count,rng);stale=False
   try:oldbook.current()
   except ValueError:stale=True
   require(stale,'prior source codebook still current')
   book=Book(w);matched=[p for p in book.m.pages if shapes(p)==shape];require(len(matched)==1,'actual page shape changed, no reuse')
   page=matched[0];require(np.max(abs(page.design(book.m.seed)-A))<1e-15,'current actual design differs')
   real=pack(page,book.fields);changed=int(sum(np.max(abs(real[b]-old[b]))>1e-12 for b in blocks(page)))
   out.extend(run_arm(book,page,A,G,D,page.vector,old,'revision_'+str(count)))
   mut.append(dict(selected=selected,changed_slots=changed,current_state=book.state));old=real;oldbook=book
  noisy=page.vector+rng.normal(0,.01,len(page.vector));out.extend(run_arm(book,page,A,G,D,noisy,old,'detached_noise'))
  for x in out:
   if x['label']=='detached_noise':require(not x['verified'],'noisy detached page admitted')
   elif x['arm'] in ('lstsq','cached_dual'):require(x['verified'],'exact current source control failed')
  result=dict(seed=seed,width=w['width'],slots=len(page.slots),groups=len(grouping(page)),design_shape=A.shape,design_B=A.nbytes,gram_B=G.nbytes,dual_B=D.nbytes,bootstrap_ns=bootstrap,mutations=mut,arms=out)
  allr.append(result);print(seed,result['slots'],[(x['label'],x['arm'],x['verified'],x['result']['events'],x['ns']/1e6) for x in out],flush=True)
 Path('pages.json').write_bytes(encode(allr))
if __name__=='__main__':main()
