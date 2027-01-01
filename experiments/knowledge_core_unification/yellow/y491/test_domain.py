import copy
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y491.domain_model import fit,evaluate,feature
from experiments.knowledge_core_unification.yellow.y489.adaptive import config
from experiments.knowledge_core_unification.yellow.y491.domain_train import replay_owner

def panel(owner,cohort):
 rows=[];eps=[]
 for ep in range(3):
  rr=[]
  for t in range(41,105):
   for z in range(2):
    ev=t%3==0;rr.append(dict(episode=ep,tick=t,pre_tick=t-1,history_end=t-1,column=z,event=ev,pre=dict(chem=[0.,0.],phys=[float(ev)],q=[0.],history=[0.],threshold=float(ev),safe=True)))
  rows.extend(rr);eps.append(dict(owner=f'{owner}:{ep}',episode=ep,cohort=cohort,rows=rr))
 return dict(owner=owner,cohort=cohort,rows=rows,episodes=eps)
def test_episode_repeat_clock_owner_group():
 f=[panel(1,'fit'),panel(2,'fit')];c=[panel(3,'cal'),panel(4,'cal')];m=fit(f,c,'phys');h=[panel(5,'held')];r=evaluate(m,h)[0];assert r['n']==384 and r['fp']==0 and r['tp']>0
 # Episode ID is receipt identity only, not a feature.
 a=h[0]['rows'][0];b=copy.deepcopy(a);b['episode']=99;assert np.array_equal(feature(a,'phys'),feature(b,'phys'))
 with pytest.raises(ValueError):evaluate(m,[panel(1,'held')])
 f[0]['rows'][1]['column']=f[0]['rows'][0]['column']
 with pytest.raises(ValueError):fit(f,c,'phys')
def test_episode_reset_not_carrying_future():
 p=panel(1,'held');c=config(4,.05,-1,2,bootstrap=.8);r=replay_owner(p,c,'voltage');assert len(r['episodes'])==3
 # Each restored episode starts independently, equal actual rows yield same counts.
 assert len({(e['tp'],e['fp'],e['learned_changes']) for e in r['episodes']})==1
 q=copy.deepcopy(p);q['episodes'][0]['rows'][-1]['event']=not q['episodes'][0]['rows'][-1]['event'];a=replay_owner(q,c,'voltage');assert a['episodes'][1:]==r['episodes'][1:]
