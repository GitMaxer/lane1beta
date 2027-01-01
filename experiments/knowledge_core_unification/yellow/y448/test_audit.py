"""Synthetic envelope checks only; actual independent audit separate."""
from copy import deepcopy
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y442.physio_cover import pin
if __package__:
 from .audit import verify_warm,check_frame,qsum
else:
 from audit import verify_warm,check_frame,qsum

def packed(a):
 a=np.asarray(a);raw=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=raw.hex(),sha=sha256(raw).hexdigest())

def fixture():
 q=[]
 for i in range(4):
  frames=[dict(tick=t,spikes=packed(np.zeros((2,1,128),np.float32)),source=packed(np.full((1,128),-1,np.int64)),mesh=packed(np.zeros((1,128),np.float32)),zone_state=packed(np.array([[.9,.05,0],[.8,.1,0]],np.float32))) for t in range(i*8+1,(i+1)*8+1)]
  q.append(dict(query=i,start=[8*i,8*i],end=[8*(i+1),8*(i+1)],before=f's{i}',after=f's{i+1}',frames=frames))
 warm=dict(birth_sha='s0',warmed_sha='s4',warmed_rng='rng',queries=q,physical_ticks=32)
 pool=dict(tick=32,last_frame_sha=pin(q[-1]['frames'][-1]),presented_zone=q[-1]['frames'][-1]['zone_state'],zone_atp=[.9,.8],zone_ado=[.05,.1],atp_mean=.85)
 return dict(warmup=warm,baseline='s4',baseline_rng='rng',warmed_final_sha='s4',final_warmed_clocks=[32,32],monitored_learning_unchanged=True,current_pool=pool,observation_pin=pin(pool))

def test_exact_warm_chain_and_quiet_observed():
 x=fixture();r=verify_warm(x);assert r[1:4]==(32,0,0)

@pytest.mark.parametrize('bad',['rollback','clock','missing','chain','learning','pool','frame','rng'])
def test_refuse_tamper(bad):
 x=fixture()
 if bad=='rollback':x['warmed_final_sha']='s0'
 elif bad=='clock':x['warmup']['queries'][2]['end']=[24,25]
 elif bad=='missing':x['warmup']['queries'][2]['frames'].pop()
 elif bad=='chain':x['warmup']['queries'][2]['before']='wrong'
 elif bad=='learning':x['monitored_learning_unchanged']=False
 elif bad=='pool':x['current_pool']['zone_atp'][0]=.1
 elif bad=='frame':x['warmup']['queries'][0]['frames'][0]['spikes']['sha']='0'*64
 elif bad=='rng':x['baseline_rng']='foreign'
 with pytest.raises(ValueError):verify_warm(x)

def test_exact_dose_numbers():
 a=np.array([.25,.125],np.float32);b=np.array([.125,.25],np.float32);assert qsum(a)==qsum(b)
 c=b.copy();c[0]=np.nextafter(c[0],np.float32(np.inf));assert qsum(a)!=qsum(c)
