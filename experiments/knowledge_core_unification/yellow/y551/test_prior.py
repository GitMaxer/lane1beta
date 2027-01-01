import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack
from experiments.knowledge_core_unification.yellow.y551.prior import defer
def fixture():
 p=pack(np.ones(2,dtype='f4'));s=pack(np.zeros((2,1,128),dtype='f4'));f=dict(tick=1,active=[0,1],spikes=s,source=pack(np.full((1,128),-1,dtype='i8')))
 l=dict(plan=dict(mode='stock',reason='stock_control',extra_units=0),after=dict(status='stock_verified',dose_exact=True,safe_actual_dose=True,mask_exact=True,actual_count=0))
 return dict(subset=[0,1],status='refused',raw=dict(fatal=False,receipt=dict(frame=f,decision=dict(tick=1,targets=[p,p]),deliveries=[dict(status='exact',realized=p),dict(status='exact',realized=p)],qualified=[False,False]),local_rows=[dict(l),dict(l)],measured_branch=[[1.],[1.]]))
def test_defer_actual_joint_and_periodic():
 j=fixture();assert defer(j,0)==(0,1) and defer(j,1)==(0,1) and defer(j,2)==()
 assert defer(j,0,mode='preview_active')==()
def test_refuse_ambiguous():
 j=fixture();j['raw']['measured_branch'][0]=None;assert defer(j,0)==(1,)
 j['raw']['fatal']=True;assert defer(j,0)==()
def test_local_event_or_wrong_action_not_deferred():
 j=fixture();j['raw']['local_rows'][0]=None;assert defer(j,0)==(1,)
 j['status']='qualified';assert defer(j,0)==()
