from experiments.knowledge_core_unification.yellow.y615.replay import rank,consume,beta_prior,beta_score
def r(z,p,active,ok):
 return dict(zone=z,markov=p,mass=10+z,active=active,qualified=ok,tonic=0)
def test_prespecified_fallback_only_and_refusal():
 rows=[r(0,.8,False,False),r(1,.7,True,False),r(2,.6,True,True)]
 selected=rank(rows,lambda r:r['markov'],2)
 assert [r['zone'] for r in selected]==[0,1] and not consume(selected)['qualified']
 assert consume(selected)['active_attempts']==1
 assert consume(rank(rows,lambda r:r['markov'],3))['zone']==2
def test_conditional_beta_inactive_does_not_change_fit():
 rows=[r(0,.8,True,True),r(1,.7,True,False)]
 a,b=beta_prior(rows);a2,b2=beta_prior(rows+[r(2,.2,False,False)])
 assert (a==a2).all() and (b==b2).all()
 assert beta_score(rows[0],a,b)>beta_score(rows[1],a,b)
