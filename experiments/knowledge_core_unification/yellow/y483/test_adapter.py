import json,copy
from hashlib import sha256
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y483.adapter import load,pre_features,stat,PYR,DEN,STAT

def pack(a):
 a=np.asarray(a);b=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=b.hex(),sha=sha256(b).hexdigest())
def panel():
 hist=[[False,False]]*8;rows=[];a=np.full(128,-60,dtype='f4');refr=np.zeros(128,dtype='f4');raw=dict(v_s=pack(a),v_d=pack(a),refr=pack(refr));pyr={k:stat(refr if k=='refr' else a) for k in PYR};dend={k:stat(a) for k in DEN};phys=dict(pyr=pyr,dendrite=dend,refr_eligible=1.)
 for i in range(120):
  tick=i+9;ev=[i%2==0,i%3==0];sp=np.zeros((2,1,128),dtype='f4');sp[0,0,0]=ev[0];sp[1,0,0]=ev[1];pre=dict(clock=[tick-1,tick-1],context=0,slot=i%8,phase='awake',chem=[[.9,.1,.1,.1]]*2,phys=[phys,phys],mesh=stat(a),input=stat(a),history=hist[-8:],pyr_raw=[raw,raw]);f=dict(tick=tick,active=[0,1],spikes=pack(sp),source=pack(np.array([0,1],dtype='i4')));rows.append(dict(pre=pre,frame=f,targets=ev));hist.append(ev)
 return dict(seed=27911,cohort='fit',trained=False,status='complete',rows=rows,physical_ticks=128,stat_names=list(STAT),pyr_names=list(PYR),dendrite_names=list(DEN),warmup_events=hist[:8])
def test_exact_history_and_current_pair(tmp_path):
 x=panel();p=tmp_path/'a.json';p.write_text(json.dumps(x));r=load(p);assert len(r['rows'])==240 and r['rows'][0]['pre']==pre_features(x['rows'][0]['pre'],0)
 for update in ['history','clock','target','raw_hash']:
  y=copy.deepcopy(x)
  if update=='history':y['rows'][3]['pre']['history'][-1][0]=not y['rows'][3]['pre']['history'][-1][0]
  elif update=='clock':y['rows'][0]['pre']['clock'][0]+=1
  elif update=='target':y['rows'][0]['targets'][1]=False
  else:y['rows'][0]['pre']['pyr_raw'][0]['v_s']['sha']='0'*64
  p.write_text(json.dumps(y))
  with pytest.raises(ValueError):load(p)
