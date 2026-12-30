"""Actual native CA3 methods on isolated small bank fixture; no Flat acquisition."""
import math,unittest
import torch
from run_g11 import *
from relation_gate import ReadoutBanks,digest
from test_gate import Core,begin,end
from types import SimpleNamespace
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def pair():
 return [Source(f"s{i}",0,f"The card is {w}. Report its color.".encode(),"train","A",0)for i,w in enumerate(("tan","red"))]
class TestNativeSeam(unittest.TestCase):
 def test_source_key_template_roles_no_teacher(self):
  ss=pair();a=Source("held",0,b"A tan scarf lies here. Tell its color.","heldout","A",2)
  self.assertEqual(source_key(ss[0]),source_key(a));self.assertNotEqual(source_key(ss[0]),source_key(ss[1]))
  self.assertIsNone(literal(b"The card is red and tan. Report its color."))
  self.assertIsNone(literal(b"The card is red. Do not report its color."))
  self.assertEqual(len(verify_pins()),12)
 def test_equal_actual_angle_and_zero(self):
  q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
  for mode in ("source_cue","common_cue_sham"):
   x=[transport(q,source_key(s),mode)for s in pair()]
   self.assertAlmostEqual(x[0][1]["angle"],ANGLE,places=6)
   self.assertAlmostEqual(x[1][1]["angle"],ANGLE,places=6)
   self.assertAlmostEqual(float(x[0][0].norm()),1.,places=6)
   self.assertEqual(torch.equal(x[0][0],x[1][0]),mode=="common_cue_sham")
   zero=torch.zeros(64);z,r=transport(zero,source_key(pair()[0]),mode);self.assertIs(z,zero);self.assertEqual(r["status"],"zero_no_cue")
 def test_actual_keyed_writer_and_apical_onset(self):
  q=torch.arange(1,65,dtype=torch.float32);q=q/q.norm()
  for mode in ARMS:
   ss=pair();c=Core();ro=c.dendritic_plateau_readout;g=Gate(c,ss,"stock"if mode=="stock"else"keyed",lambda r:None,key_fn=source_key,parse_fn=literal)
   def train(labels):
    out=[]
    with g.scope([s.source_id for s in ss]):
     for s in ss:
      begin(g,s,True)
      x,_=transport(q,source_key(s),mode)
      out.append(torch.nn.functional.normalize(x,dim=0))
      end(g,s)
     rows=[]
     for x,label in zip(out,labels):
      r=ReadoutBanks._imprint_ca3_pole(ro,x,[1,2],[label],1.)
      ro.register_episode_trace(r,[label]);rows.append(r)
    return rows
   rows=train((13,17))
   self.assertEqual(rows,[0,0]if mode=="stock"else[0,1])
   if mode!="stock":
    out=[Flat._language_apical_cue(c,{"trace_status":"unique","trace":[13+i],"pole_idx":r},0)for i,r in enumerate(rows)]
    self.assertEqual(torch.equal(out[0],out[1]),mode!="source_cue")
    if mode=="source_cue":self.assertLess(float(out[0]@out[1]),.985)
    # Native actual cleanup retrieves correct established source row, not
    # teacher identity; witness uses the returned actual tensor object.
    with g.scope():
     for i,s in enumerate(ss):
      begin(g,s,False)
      x,_=transport(q,source_key(s),mode)
      wit=provenance.Witness(ro)
      p,info=wit.cleanup(ro.clean_up_stimulus_in_ca3_attractor,x)
      self.assertEqual(wit.selected_row(p),rows[i]);wit.close();end(g,s)
 def test_apical_missing_witness_never_global_resolves(self):
  q=torch.ones(64)/8
  calls=[]
  def original(q):calls.append(True);return {"pole_idx":99}
  ap=SimpleNamespace(valid=lambda:None,active_token=True)
  out,why=witnessed_apical(ap,original,q)
  self.assertIsNone(out);self.assertEqual(why,"no_current_source_row_witness");self.assertFalse(calls)
  out,why=witnessed_apical(None,original,q)
  self.assertEqual(out["pole_idx"],99);self.assertEqual(why,"stock");self.assertEqual(calls,[True])
 def test_empty_qualified_view_refuses_foreign_bank(self):
  c=Core();ro=c.dendritic_plateau_readout;q=torch.ones(64)/8
  ReadoutBanks._imprint_ca3_pole(ro,q,[1,2],[13],1.)
  before=digest(ro);p,info=empty_cleanup(ro,q)
  self.assertFalse(info);self.assertTrue(ro.last_ca3_no_match);self.assertEqual(ro.last_top_pole_idx,-1)
  self.assertTrue(torch.equal(q,p));self.assertEqual(before,digest(ro))
 def test_actual_row_allocation_independent_of_label(self):
  ss=pair();q=torch.ones(64)/8;outputs=[]
  for labels in ((13,17),(17,13)):
   c=Core();ro=c.dendritic_plateau_readout;g=Gate(c,ss,"keyed",lambda r:None,key_fn=source_key,parse_fn=literal)
   with g.scope([s.source_id for s in ss]):
    qq=[]
    for s in ss:begin(g,s,True);qq.append(torch.nn.functional.normalize(transport(q,source_key(s),"source_cue")[0],dim=0));end(g,s)
    r=[]
    for x,label in zip(qq,labels):
     i=ReadoutBanks._imprint_ca3_pole(ro,x,[1,2],[label],1.);ro.register_episode_trace(i,[label]);r.append(i)
   outputs.append((r,ro.w_ca3_attractors.clone()))
  self.assertEqual(outputs[0][0],outputs[1][0]);self.assertTrue(torch.equal(outputs[0][1],outputs[1][1]))
if __name__=="__main__":unittest.main()
