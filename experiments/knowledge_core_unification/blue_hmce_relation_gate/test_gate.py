"""Isolated native bank arithmetic and source scope; no Flat acquisition."""
import unittest
import torch
from relation_gate import Gate,ReadoutBanks,ReadoutMath,relation,digest
import source_panel as sp
class Bank:
 def __init__(self):
  self.w_ca3_attractors=torch.empty((0,64),dtype=torch.float32);self.w_ca3_sdr=torch.empty((0,2048),dtype=torch.float32);self.w_ca3_salience=torch.empty(0,dtype=torch.float32);self.sdr_column_usage=torch.ones(2048,dtype=torch.float32)
 def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
 def clean_up_stimulus_in_ca3_attractor(self,q,*a,**kw):return ReadoutMath.clean_up_stimulus_in_ca3_attractor(self,q,*a,**kw)
 def register_episode_trace(self,row,token_ids):return 'fixture_only'
class Core:
 def __init__(self):self.dendritic_plateau_readout=Bank()
def selected():
 keys={'A-train-0-0-sender-0','A-train-0-1-sender-0'}
 return [s for s in sp.sources('A')if s.source_id in keys]
def begin(g,s,train):
 g.source_event(dict(stage='hmce_begin',source=s.source_id,raw_sha=s.digest,split=s.split,prompt_ids=[1,2,3],train=train))
def end(g,s):g.source_event(dict(stage='hmce_selected',source=s.source_id))
class TestGate(unittest.TestCase):
 def test_orientation_actual_writer(self):
  ss=selected();self.assertNotEqual(relation(ss[0]),relation(ss[1]));q=torch.ones(64)/8;out={}
  for mode in ('stock','keyed','route_sham'):
   c=Core();ro=c.dendritic_plateau_readout;logs=[];g=Gate(c,ss,mode,logs.append)
   with g.scope([s.source_id for s in ss]):
    for s in ss:begin(g,s,True);end(g,s)
    for i in range(2):
     row=ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[5+i],1.)
     ro.register_episode_trace(row,[5+i])
   self.assertEqual(len(g.rows),1 if mode=='stock'else 2)
   out[mode]=digest(ro)
   with g.scope():
    for s in ss:
     begin(g,s,False);ro.clean_up_stimulus_in_ca3_attractor(q);end(g,s)
   if mode!='stock':self.assertEqual(sum(r.get('eligible',0)==1 for r in logs),2)
  self.assertEqual(out['keyed'],out['route_sham'])
 def test_source_key_not_target(self):
  s=selected();q=torch.ones(64)/8
  events=[]
  for lab in (6,20):
   c=Core();g=Gate(c,s,'keyed',lambda r:events.append(r));ro=c.dendritic_plateau_readout
   with g.scope([z.source_id for z in s]):
    for z in s:begin(g,z,True);end(g,z)
    for i in range(2):
     row=ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[lab+i],1.);ro.register_episode_trace(row,[lab+i])
  z=[r for r in events if r['stage']=='relation_write']
  self.assertEqual([(r['source'],r['eligible'],r['row'])for r in z[:2]],[(r['source'],r['eligible'],r['row'])for r in z[2:]])
 def test_refuse_wrong_source(self):
  ss=selected();c=Core();g=Gate(c,ss,'keyed',lambda r:None)
  with self.assertRaises(RuntimeError):
   with g.scope([ss[0].source_id]):begin(g,ss[1],True)
if __name__=='__main__':unittest.main(verbosity=2)
