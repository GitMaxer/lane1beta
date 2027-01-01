"""Hierarchical sparse pair/object cleanup over actual-anchor adapter; proposal-only."""
import numpy as np
from collections import Counter
from dataclasses import dataclass
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.microfield.geometry import VERTICES
from geometry26 import field,perturb
MARGIN=.08;FLOOR=.35;CAP=16
FLAVORS=('clean','noisy','partial','alias_no_bound','mixed','unknown','opposed_context')
STARTS=(1,2,4,8)
def sparse(v,rng,coverage=1.,flip=.0):
 q=np.asarray(v,dtype=float).copy();mask=rng.choice(len(q),int(round(len(q)*coverage)),replace=False);keep=np.zeros(len(q),dtype=bool);keep[mask]=True;q[~keep]=0
 if flip and len(mask):q[rng.choice(mask,int(round(len(mask)*flip)),replace=False)]*=-1
 return q
def unit(q):
 q=np.asarray(q,dtype=float);z=np.sum(abs(q));return q/z if z else q
def mixfield(a,b):
 return Field(tuple((i,round((l+m)/2),tuple(map(float,(np.asarray(p)+q)/2))) for (i,l,p),(j,m,q) in zip(a.rows,b.rows,strict=True) if i==j))
def panel(book,seed):
 rng=np.random.default_rng(seed+300000);rows=[];N=len(book.tuples);cbook,rbook,obook=book.factors
 for flavor in FLAVORS:
  for j in range(6):
   t=book.tuples[int(rng.integers(N))];idx=book.index(t);alt=book.tuples[int(rng.integers(N))]
   while alt==t:alt=book.tuples[int(rng.integers(N))]
   jdx=book.index(alt);bound=book.product[idx];f=book.flat_fields[idx];c,r,_=t;truth=(idx,)
   if flavor=='clean':y=sparse(bound,rng,1.,.04);qc=sparse(cbook[c],rng,.8,.10);qr=sparse(rbook[r],rng,.8,.10);cue=perturb(f,rng,.03,0)
   elif flavor=='noisy':y=sparse(bound,rng,.65,.25);qc=sparse(cbook[c],rng,.5,.25);qr=sparse(rbook[r],rng,.5,.25);cue=perturb(f,rng,.20,1)
   elif flavor=='partial':y=sparse(bound,rng,.25,.20);qc=np.zeros(book.m.width) if j%2 else sparse(cbook[c],rng,.35,.30);qr=np.zeros(book.m.width) if j%2==0 else sparse(rbook[r],rng,.35,.30);cue=perturb(f,rng,.2,2)
   elif flavor=='alias_no_bound':
    y=np.zeros(book.m.width);qc=sparse(cbook[c],rng,1.,.0);qr=sparse(rbook[r],rng,1.,.0);cue=f
    # True intent not identifiable from an exact alias field alone.
    truth=tuple(i for i,z in enumerate(book.tuples) if z[:2]==t[:2] and distance(cue,book.flat_fields[i])[0]<1e-12)
   elif flavor=='mixed':y=sparse((bound.astype(float)+book.product[jdx])/2,rng,.75,.05);qc=sparse((cbook[c].astype(float)+cbook[alt[0]])/2,rng,.7,.08);qr=sparse((rbook[r].astype(float)+rbook[alt[1]])/2,rng,.7,.08);cue=mixfield(f,book.flat_fields[jdx]);truth=(idx,jdx)
   elif flavor=='unknown':y=sparse(rng.choice((-1,1),book.m.width),rng,.5,.0);qc=sparse(rng.choice((-1,1),book.m.width),rng,.5,.0);qr=sparse(rng.choice((-1,1),book.m.width),rng,.5,.0);cue=field(rng);truth=()
   else:y=sparse(bound,rng,.65,.2);qc=sparse(cbook[(c+1)%len(cbook)],rng,1.,0.);qr=sparse(rbook[r],rng,.7,.1);cue=perturb(f,rng,.1,1)
   rows.append(dict(kind=flavor,j=j,truth=truth,target=idx,alternate=jdx,y=y,qc=qc,qr=qr,cue=cue))
 return rows

class Work:
 def __init__(self,book):
  self.book=book;self.np=book.pair.shape[0];self.no=book.shape[2];self.width=book.m.width
  self.A=book.pair.astype(np.float64);self.O=book.factors[2].astype(np.float64);self.flat=book.product.astype(np.float64);self.C=book.factors[0].astype(np.float64);self.R=book.factors[1].astype(np.float64)
  self.l=np.array([[l for _,l,p in f.rows] for f in book.flat_fields],dtype=float);self.p=np.array([[p for _,l,p in f.rows] for f in book.flat_fields],dtype=float);self.facets=tuple(i for i,_,_ in book.flat_fields[0].rows)
  require(all(tuple(i for i,_,_ in f.rows)==self.facets for f in book.flat_fields),'aligned actual source field facets')
 def prepare(self,q):
  self.book.current();active=np.flatnonzero(q['y']);y=unit(q['y'])[active];qc=self.C@unit(q['qc']);qr=self.R@unit(q['qr']);indices=[self.facets.index(i) for i,_,_ in q['cue'].rows];lev=np.array([l for _,l,_ in q['cue'].rows]);p=np.array([p for _,_,p in q['cue'].rows])
  dif=(self.p[:,indices,:]-p)@VERTICES;d=np.mean(.5*np.sum(dif*dif,axis=-1)/3.+.5*((self.l[:,indices]-lev)/63)**2,axis=1)
  # exact actual stock scalar HKB metric verification, shared by every method.
  scalar=np.array([distance(q['cue'],f,.5)[0] for f in self.book.flat_fields]);require(np.max(abs(d-scalar))<1e-12,'field distance vector/scalar mismatch')
  typed=.2*(qc[:,None]+qr[None,:]);side=typed.reshape(-1,1)-.35*d.reshape(self.np,self.no)
  return Prep(self,active,y,side,float(len(active)/self.width),d)
@dataclass
class Prep:
 w:Work
 active:np.ndarray
 y:np.ndarray
 side:np.ndarray
 coverage:float
 field_distance:np.ndarray
 def idx(self,p,o):return p*self.w.no+o
 def value(self,p,o):return float((self.w.A[p,self.active]*self.w.O[o,self.active])@self.y+self.side[p,o])
 def pair_scores(self,o):return self.w.A[:,self.active]@(self.y*self.w.O[o,self.active])+self.side[:,o]
 def object_scores(self,p):return self.w.O[:,self.active]@(self.y*self.w.A[p,self.active])+self.side[p]
 def bounds(self):return self.w.flat[:,self.active]@self.y
 def result(self,ids,scores):
  if not len(ids):return dict(top=None,runner=None,score=None,margin=None,status='no_converged_proposal')
  ordered=sorted(zip(map(int,ids),map(float,scores)),key=lambda x:(-round(x[1],12),x[0]));top,val=ordered[0];runner,gap=(ordered[1][0],val-ordered[1][1]) if len(ordered)>1 else (None,None)
  status='candidate_only' if self.coverage>=.25 and val>=FLOOR and (gap is None or gap>=MARGIN) else 'cue_abstain' if self.coverage<.25 or val<FLOOR else 'ambiguous'
  return dict(top=top,runner=runner,score=val,margin=gap,status=status)

def flat(p):
 scores=p.bounds()+p.side.ravel();return p.result(np.arange(len(scores)),scores),dict(comparisons=len(scores),coords=len(scores)*len(p.active))

def exact_bound(p):
 # Exact top-two certificate from partial coordinate dot and remaining L1 upper bound.
 n=p.w.np*p.w.no;ids=np.argsort(p.side.ravel(),kind='stable')[-2:];known={int(i):p.value(int(i)//p.w.no,int(i)%p.w.no) for i in ids};floor=min(known.values());alive=np.array([i for i in range(n) if i not in known]);partial=p.side.ravel()[alive].copy();coords=2*len(p.active);scored=2
 for j in range(0,len(p.active),16):
  block=p.active[j:j+16];y=p.y[j:j+16];partial+=p.w.flat[np.ix_(alive,block)]@y;coords+=len(alive)*len(block)
  remainder=float(np.sum(abs(p.y[j+16:])));keep=partial+remainder>=floor-1e-12;alive=alive[keep];partial=partial[keep]
  if not len(alive):break
 # If empty active input, every side value exact; all retained evaluated.
 for i,s in zip(alive,partial):known[int(i)]=float(s);scored+=1
 return p.result(tuple(known),tuple(known.values())),dict(comparisons=scored,coords=coords,pruned=n-scored)

def beam(p,budget):
 # One-shot strong typed pair shortlist, exact object matches within it.
 n=p.w.np;no=p.w.no
 groups=max(0,min(n,(budget-n)//no))
 if groups==0:return p.result([],[]),dict(comparisons=n,coords=n*len(p.active),pairs=0)
 # marginal product message + strongest actual side field/typed prior per pair
 rough=p.w.A[:,p.active]@(p.y*p.w.O[:,p.active].mean(axis=0))+np.max(p.side,axis=1)
 pairids=np.argsort(-rough,kind='stable')[:groups];ids=[];vals=[]
 for i in pairids:
  ids.extend(range(int(i)*no,(int(i)+1)*no));vals.extend(p.object_scores(int(i)))
 return p.result(ids,vals),dict(comparisons=n+groups*no,coords=(n+groups*no)*len(p.active),pairs=groups)

def best(scores,current):
 m=float(np.max(scores));return int(current) if abs(float(scores[current])-m)<1e-12 else int(np.argmax(scores))

def resonance(p,starts,seed,synchronous=False):
 rng=np.random.default_rng(seed);solutions={};comp=events=converged=cycles=capped=0;initial=[]
 for s in range(starts):
  pair=int(np.argmax(p.side.max(axis=1))) if s==0 else int(rng.integers(p.w.np));obj=int(np.argmax(p.side.max(axis=0))) if s==0 else int(rng.integers(p.w.no));initial.append((pair,obj));seen=set();dirty=[0,1];stable=False
  if synchronous:
   for _ in range(CAP//2):
    if (pair,obj) in seen:cycles+=1;break
    seen.add((pair,obj));npair=best(p.pair_scores(obj),pair);nobj=best(p.object_scores(pair),obj);comp+=p.w.np+p.w.no;events+=2
    if (npair,nobj)==(pair,obj):stable=True;break
    pair,obj=npair,nobj
   else:capped+=1
  else:
   local=0
   while dirty and local<CAP:
    st=(pair,obj,tuple(dirty))
    if st in seen:cycles+=1;break
    seen.add(st);factor=dirty.pop(0);local+=1;events+=1
    if factor==0:
     new=best(p.pair_scores(obj),pair);comp+=p.w.np
     if new!=pair:
      pair=new
      if 1 not in dirty:dirty.append(1)
    else:
     new=best(p.object_scores(pair),obj);comp+=p.w.no
     if new!=obj:
      obj=new
      if 0 not in dirty:dirty.append(0)
   if not dirty:stable=True
   elif local>=CAP:capped+=1
  if stable:converged+=1;idx=p.idx(pair,obj);solutions[idx]=p.value(pair,obj)
 return p.result(tuple(solutions),tuple(solutions.values())),dict(comparisons=comp,coords=comp*len(p.active),events=events,converged=converged,cycles=cycles,capped=capped,starts=starts,distinct=len(solutions))
