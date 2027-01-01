"""Fixed observational event-union history transfer, and original passive
threshold control. No FIT or adaptation to native prospective pilot outcomes.
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy as Domain
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy as Passive
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features,unpack
HISTORY_SHA='207aa4942c8c21727b011d89b08d915f7a9abf773f65db5b2cb2d9b2b3f28170'
HISTORY_ID='cab8d7f70c45a3a126f12ca8c8f0e0ee9480f7433e00ecd287477449ad07f776'
PASSIVE_SHA='67d080c6008da2c4ef14d042542734472b32e85bd5022a663d616eed39b46a7d'
def load(path,pin):
 raw=Path(path).read_bytes()
 if sha256(raw).hexdigest()!=pin:raise ValueError('immutable calibrated policy seal')
 return json.loads(raw)
def adapt(pre,z,mode):
 p=pre_features(pre,z)
 if mode=='history':p['safe']=bool(p['safe'] and np.any(unpack(pre['pyr_raw'][z]['refr'])<=0))
 return p
class Gate:
 def __init__(self,mode,history_path,passive_path):
  self.mode=mode
  if mode=='history':
   raw=load(history_path,HISTORY_SHA);obj=raw['models']['union']['history']['model'];self.base=Domain(**obj)
   if self.base.identity!=HISTORY_ID or self.base.mode!='history' or self.base.threshold!=.9977021534407202:raise ValueError('immutable union-history identity')
   self.identity=sha256((HISTORY_SHA+HISTORY_ID+':pre-refractory-necessary').encode()).hexdigest()
  elif mode=='passive':
   raw=load(passive_path,PASSIVE_SHA);obj=raw['models']['threshold'];self.base=Passive(**{k:tuple(v) if isinstance(v,list) else v for k,v in obj.items()});self.identity=self.base.identity
  else:raise ValueError('fixed gate')
 def predict(self,row):return self.base.predict(row)
