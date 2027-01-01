import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y535.refractory import predict
def test_block_and_idle_release():
 x=np.full(128,2.,dtype='f4');a,r=predict(x,clock=5,next_tick=6,last_active=5,dt=1.,zone=0);assert r['status']=='impossible_own_spike' and r['eligible']==0
 a,r=predict(x,clock=5,next_tick=6,last_active=3,dt=1.,zone=0);assert r['status']=='unknown' and r['eligible']==128 and np.all(a==0)
def test_current_and_shape_refuse():
 x=np.zeros(128,dtype='f4')
 with pytest.raises(ValueError):predict(x,clock=5,next_tick=7,last_active=5,dt=1.,zone=0)
 with pytest.raises(ValueError):predict(x,clock=5,next_tick=6,last_active=5,dt=2.,zone=0)
 with pytest.raises(ValueError):predict(x,clock=5,next_tick=6,last_active=6,dt=1.,zone=0)
