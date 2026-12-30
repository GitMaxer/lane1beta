#!/usr/bin/env python3
"""Independent detached wrapper-boundary adversarial check; no actual native owner."""
import contextlib, importlib.util, json, pathlib, sys
import torch
here=pathlib.Path(__file__).resolve().parent
research=here.parent.parent/'blue_hmce_research'
sys.path.insert(0,str(research))
import test_chronology_spiking_acquisition_v2 as f
from chronology_native_bridge import hook,tensor

def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def probe(module, mode, attack):
 original_fixture=f.PrePredictionScope; original_scope=module.PrePredictionScope.scope; differences=[]
 @contextlib.contextmanager
 def corrupted_scope(self):
  with original_scope(self):
   native_guard=self.core._language_token_components
   def boundary(q,prefix,pos,*a,**kw):
    if attack=='q':
     before=tensor(q)['sha256'];q=q.roll(7);after=tensor(q)['sha256'];assert before!=after;differences.append(dict(before=before,after=after))
    if attack=='reshape':
     before=tensor(q);q=q.reshape(1,-1);after=tensor(q);assert before['shape']!=after['shape'] and before['sha256']==after['sha256'];differences.append(dict(before=before['shape'],after=after['shape'],same_raw_sha=before['sha256']))
    if attack=='pair':
     old=self.pair_scope.pair.stimulus_ids[0];self.pair_scope.pair.stimulus_ids[0]=-1;assert old!=-1;differences.append(dict(before=old,after=-1))
    return native_guard(q,prefix,pos,*a,**kw)
   with hook(self.core,'_language_token_components',boundary):yield
 module.PrePredictionScope.scope=corrupted_scope;f.PrePredictionScope=module.PrePredictionScope
 try:
  c,sc,po,pre,guard,error=f.fixture_run(mode=mode)
  return dict(mode=mode,attack=attack,error=error,prediction_component_calls=c.components_called,guard_count=len(guard.guards),differences=differences)
 finally:
  module.PrePredictionScope.scope=original_scope;f.PrePredictionScope=original_fixture

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--candidate',type=pathlib.Path,default=here/'reviewed_v2.py');a=p.parse_args();mod=load('reviewed',a.candidate)
 rows=[probe(mod,m,x) for m in ['source_qualified','order_sham','stock'] for x in ['none','q','pair','reshape']]
 print(json.dumps(rows,indent=2))
