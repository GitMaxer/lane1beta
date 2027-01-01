import numpy as np,torch
from types import SimpleNamespace
from experiments.knowledge_core_unification.yellow.y515.carrier24 import mask_transmit

def test_mask_is_not_measured_amplitude_or_direct_lookup():
 class Bridge:
  sha='b';chart_sha='c'
  def transmit(self,*a):return None,{}
  def matrices(self):
   F=np.eye(2);P=np.eye(2);Q=np.eye(2);return F,P,Q
  def context(self,p,r):return np.array([0.,1.]),1.,0.
 packet=SimpleNamespace(h=lambda:np.array([.2,.9]),source_pin='s')
 q=SimpleNamespace(validate=lambda m:packet);pin=SimpleNamespace(verify=lambda *a:None);rec=SimpleNamespace(max_error=0.,native_sha='r',source_pin='s')
 y,md=mask_transmit(Bridge(),torch.zeros(2),rec,SimpleNamespace(map_sha="c"),None,None,q,pin,np.zeros(2))
 assert md['coefficient']==[1.,1.] and md['mask_positive']==2 and md['control']=='mask_only'
 assert torch.allclose(y,torch.tensor([.5,.5+2**-.5]))
