import random,pytest
from experiments.knowledge_core_unification.yellow.y542.horizon import choose
from experiments.knowledge_core_unification.yellow.y543.bound import plan
S=((),(0,),(1,),(0,1))
def test_exact_randomized():
 rng=random.Random(274001);n=10000;skips=calls=0
 for _ in range(n):
  specs=[];rows={};futs={}
  for s in S:
   mass=0 if not s else rng.randint(1,20)
   poss=[dict(subset=t,mass=[rng.randint(1,20),37]) for t in S[1:] if rng.random()<.75]
   actual=[x for x in poss if rng.random()<.75]
   second=[dict(subset=x['subset'],status='qualified' if rng.random()<.5 else 'refused',cost_branch=x['mass'],cost_tonic=rng.randint(0,100)) for x in actual]
   x=dict(subset=s,mass=[mass,37],possible_second=poss);specs.append(x)
   rows[s]=dict(subset=s,status='qualified' if not s or rng.random()<.65 else 'refused',cost_branch=x['mass'],cost_tonic=rng.randint(0,100),second=second)
   futs[s]=actual
  a,b=choose(list(rows.values()))
  c,d,proof=plan(specs,lambda x:rows[x['subset']],lambda x:futs[x['subset']],lambda x,y:next(z for z in x['second'] if z['subset']==y['subset']))
  assert (a,b)==(c,d)
  skips+=sum(x['status']=='dominated' for x in proof);calls+=sum(x['status']=='evaluated' for x in proof)
 assert skips>0 and calls>0
 print(dict(panels=n,proof_dominated=skips,actual_calls=calls))
def test_mutation_refusal():
 first=[dict(subset=(),mass=[0,1],possible_second=[])]
 c=dict(subset=(),status='qualified',cost_branch=[0,1],cost_tonic=0)
 with pytest.raises(ValueError,match='optimistic superset'):plan(first,lambda x:c,lambda x:[dict(subset=(0,),mass=[1,1])],lambda x,y:None)
def test_wrong_realized_mass_refused():
 first=[dict(subset=(0,),mass=[1,1],possible_second=[])]
 c=dict(subset=(0,),status='qualified',cost_branch=[2,1],cost_tonic=0)
 with pytest.raises(ValueError,match='nominal mass'):plan(first,lambda x:c,lambda x:[],lambda x,y:None)
