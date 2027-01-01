import random
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y578.lazy import select,key,ident
def case(ss,edge=(),mass=(1,1),ec=(0,1)):return dict(subset=ss,edge=edge,mass=mass,edge_cost=ec)
def result(s,n,ok):return dict(subset=s['subset'],edge=s['edge'],edge_cost=s['edge_cost'],cost_tonic=n,cost_branch=s['mass'],status='qualified' if ok else 'refused')
def test_stock_zero_prunes_boost_same_branch():
 a=case((0,));b=case((0,),(1,0),ec=(1,1));calls=[]
 def p(s):calls.append(ident(s));return dict(status='prepared_full_conditional',minimum_units=0,zero_result=result(s,0,True))
 r,q=select([b,a],p,lambda s,p:None)
 assert ident(r)==ident(a) and calls==[ident(a)] and q[-1]['status']=='skip_stock_and_active'
def test_positive_tightening_prunes_active_not_stock():
 a=case((0,));b=case((0,),(1,0),ec=(1,1));calls=[]
 def p(s):return dict(status='prepared_full_conditional',minimum_units=5 if not s['edge'] else 6,zero_result=None)
 def active(s,p):calls.append(ident(s));return result(s,p['minimum_units'],True)
 r,q=select([a,b],p,active);assert ident(r)==ident(a) and calls==[ident(a)] and q[-1]['status']=='skip_active_after_stock'
def test_exhaustive_random_oracle():
 rng=random.Random(578)
 for _ in range(500):
  ss=[(0,),(1,),(0,1)];spec=[case(s,e,mass=(rng.randrange(1,5),4),ec=(0,1) if not e else (1,4)) for s in ss for e in ((),(2,s[0]))]
  states={ident(s):(rng.randrange(4),bool(rng.randrange(2)),bool(rng.randrange(2))) for s in spec}
  def p(s):
   n,ok,ad=states[ident(s)]
   if not ad:return dict(status='partial_or_missing_refusal')
   return dict(status='prepared_full_conditional',minimum_units=n,zero_result=result(s,n,ok) if n==0 else None)
  def active(s,p):n,ok,ad=states[ident(s)];assert ad and n>0;return result(s,n,ok)
  got,_=select(spec,p,active);eligible=[s for s in spec if all(states[ident(s)][1:])]
  want=min(eligible,key=lambda s:key(s,states[ident(s)][0])) if eligible else None
  assert (ident(got) if got else None)==(ident(want) if want else None)
