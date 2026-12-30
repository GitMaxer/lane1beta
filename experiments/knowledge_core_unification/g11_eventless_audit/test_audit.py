import base64, json, hashlib, pytest
import numpy as np
from audit import frame,summarize,arr
def pkt(x, dtype='<f4'):
    x=np.asarray(x,dtype=dtype);b=x.tobytes()
    return dict(shape=list(x.shape),dtype={'<f4':'float32','<i8':'int64'}[dtype],b64=base64.b64encode(b).decode(),sha256=hashlib.sha256(b).hexdigest())
def fixture(spike=False, proposal=False):
    z=np.zeros((4,1,256));z[1,0,0]=spike
    wi=np.full((1,256),-1);fi=np.full((1,256),-2)
    if proposal or spike: wi[0,:4]=1
    if spike and not proposal: fi[0,:4]=1
    return dict(tick=3,before=2,prep=False,position=0,active=[1,3],spikes=pkt(z),final=pkt(fi,'<i8'),winner=pkt(wi,'<i8'),weights=pkt([0,.5,0,.5]),mesh=pkt(np.ones((1,256))),input=pkt(np.ones(64)),router=pkt(np.ones((1,64))))
def test_recurrent_not_event():
    x=frame(fixture());assert x['mesh_l2']>0 and summarize([x])['final_zonal']==0
def test_proposal_not_final():
    x=frame(fixture(True,True));assert x['zonal_winners']==4 and x['final_zonal']==0 and sum(x['spikes'])==1
def test_one_spike_four_final():
    x=frame(fixture(True));assert x['final_zonal']==4 and x['final_recurrent']==252
def test_bad_sha_clock_and_gate():
    f=fixture();f['input']['sha256']='0'*64
    with pytest.raises(ValueError,match='raw SHA'):frame(f)
    f=fixture();f['tick']=4
    with pytest.raises(ValueError,match='clock'):frame(f)
    f=fixture();f['active']=[0,3]
    with pytest.raises(ValueError,match='gate'):frame(f)
