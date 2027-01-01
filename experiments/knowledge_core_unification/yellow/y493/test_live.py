import copy,json
from types import SimpleNamespace
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y489.adaptive import config
from experiments.knowledge_core_unification.yellow.y493.live import LivePolicy,features_for_tick,audit_live
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,pack,unpack
class Base:
 identity='a'*64
 def score(self,r):return .8,True

def live(control='adaptive'):
 c=config(2,.1,-1,2,control,bootstrap=.8 if control!='frozen' else None);return LivePolicy(base=Base(),selected=c,score_mode='voltage',control=control,owner=1,start_tick=10,base_sha='b'*64,seal_sha='c'*64)
def fixture(l):
 c=SimpleNamespace(electrodes=(0,1),gains=(1.,2.),positions=(0,1,2),k=2,width=128,map_sha='d'*64);x=np.zeros((2,128),dtype='f8');x[:,0:3]=[.1,.2,.3];return make_plan(x,(c,c),packet_pin='e'*64,policy_pin=l.identity),x
def pre_adapter(raw,z):return raw['features'][z]
def frame(t,ev):
 sp=np.zeros((2,1,128),dtype='f4');sp[0,0,0]=ev[0];sp[1,0,0]=ev[1];return dict(tick=t,active=[0,1],spikes=pack(sp),source=pack(np.array([0,1],dtype='i4')))
def tick(p,s,l,raw,ev):
 pair=features_for_tick(raw,s.next_tick,pre_adapter);d=propose(p,s,l,pair,tick=s.next_tick,mode='correct');ds=[deliver(q,np.zeros((1,128),dtype='f4')) for q in d['targets']];rb=[(unpack(v['realized'])[list(p.electrodes[z])]*np.asarray(p.gains[z])).tolist() for z,v in enumerate(ds)];s,r=transition(p,s,d,ds,frame(s.next_tick,ev),rb);g=l.update_after(pair,d,r['frame']);return s,dict(pre=raw,receipt=r,g_update=g)

def raw(t,v):return dict(clock=[t-1,t-1],features=[dict(threshold=v,safe=True),dict(threshold=v,safe=True)])

def test_read_only_predict_and_explicit_zone_tick():
 l=live();before=l.state_pins();r=features_for_tick(raw(11,.9),11,pre_adapter)
 assert l.predict({'pre':r[1]})==l.predict({'pre':r[1]}) and l.state_pins()==before
 with pytest.raises(KeyError):l.predict({'pre':dict(threshold=.9,safe=True)})
 with pytest.raises(ValueError):l.predict({'pre':dict(r[0],tick=12)})

def test_actual_frame_update_once_and_external_h():
 l=live();p,x=fixture(l);pin=x.tobytes();s=begin(p,10);s,r=tick(p,s,l,raw(11,.9),[False,True]);assert l.states[0].negative_max==.9 and l.states[1].negative_max is None and x.tobytes()==pin
 assert [z.count for z in l.states]==[1,1]
 with pytest.raises(ValueError):l.update_after(features_for_tick(r['pre'],11,pre_adapter),r['receipt']['decision'],r['receipt']['frame'])

def test_json_canonical_live_replay_and_every_route_tick():
 l=live();p,x=fixture(l);s=begin(p,10);rows=[]
 s,r=tick(p,s,l,raw(11,-.5),[False,False]);rows.append(r);assert l.states[0].count==1 and l.states[0].negative_max==-.5
 for v in [.9,.9,.9]:
  if s.status!='running':break
  s,r=tick(p,s,l,raw(s.next_tick,v),[True,True]);rows.append(r)
 assert s.status=='support_complete'
 rr=json.loads(json.dumps(rows));a=audit_live(p,live(),10,'correct',rr,pre_adapter=pre_adapter);assert a['g_updates']==[len(rows)]*2 and a['g_final_state']==l.state_pins()
 rr[0]['g_update']['state_after'][0]='0'*64
 with pytest.raises(ValueError):audit_live(p,live(),10,'correct',rr,pre_adapter=pre_adapter)

def test_frozen_and_shuffle_controls_have_fixed_identity():
 l=live('frozen');p,x=fixture(l);s=begin(p,10);s,r=tick(p,s,l,raw(11,0),[False,False]);assert l.states[0].count==1 and l.states[0].negative_max is None and l.states[0].learned_changes==0
 h=live('shuffle');assert h.identity!=l.identity and h.identity==live('shuffle').identity

def test_exact_compact_sealed_choices_loader():
 from pathlib import Path
 from experiments.knowledge_core_unification.yellow.y493.live import load_live
 root=Path(__file__).parents[1];m=load_live(root/'y483'/'seal.json',root/'y489'/'sealed_choices.json',score_mode='voltage',control='adaptive',owner=27971,start_tick=8)
 assert m.config.warmup==4 and m.config.guard==3 and m.config.identity=='dc06cdb86779fd26d7168272b938f03c6c59531b8c197b815c54258c74e86a4e' and len(m.identity)==64
