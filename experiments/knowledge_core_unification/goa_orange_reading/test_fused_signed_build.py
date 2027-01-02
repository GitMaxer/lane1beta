import unittest
import numpy as np
from .fused_signed_build import build_fused_signed_summary,FusedRequestInventorySession,audited_joint_build_operation_bytes
from .joint_signed_group import build_joint_summary,patterns_for,group_joint_upper,joint_query
from .slab_anchor_envelope import SlabGroups,group_summary
from .request_pattern_inventory import RequestInventorySession
from .repeated_interaction import build_anchor_block,SequenceRequest,delta_query
from .reading import LocalReadingSession,LocalPhaseChart
from .fixtures import make_bank,activation,records
from ziwago.memory.native_knowledge_core import HarmonicCode,Event

def oracle(blocks,starts,ends,keys):
    """Independent extended-precision mathematical STOCK quotient oracle."""
    values={}
    for i,b in blocks.items():
        den=(b.query_norm32*b.norm32).astype(np.longdouble);valid=den>np.longdouble('1e-12')
        den=np.where(valid,den,np.longdouble(1))
        values[i]=np.clip(b.raw_dot32.astype(np.longdouble)/den,-1,1)
    result={}
    for key in keys:
        ids,signs=key;v=sum(values[i]*s for i,s in zip(ids,signs))
        result[key]=np.asarray([np.max(v[a:e])for a,e in zip(starts,ends)],np.longdouble)
    return result

class FusedSignedBuildTests(unittest.TestCase):
 def test_same_pattern_row_oracle_and_metadata(self):
  checks=0;worst=0.
  for seed in range(12):
   rng=np.random.default_rng(seed+2601);blocks={}
   for i,d in enumerate((16,24,64,32,128,64)):
    q=rng.normal(size=d).astype(np.float32);p=(rng.normal(size=(64,d))*10**rng.uniform(-20,3,size=(64,1))).astype(np.float32)
    p[:2]=0;p[2]=1e-20;p[3]=1e-12;p[16:32]=q*(10**rng.uniform(-8,2,size=(16,1))).astype(np.float32);p[32:48]=-p[16:32];p[48:]=q+1e-6*rng.normal(size=(16,d))
    blocks[i]=build_anchor_block(i,q,tuple(p))
   starts=(0,16,32,48);ends=(16,32,48,64);allkeys=patterns_for((0,1,2),True)
   for keys in (allkeys[:1],allkeys[::19],allkeys[::12],patterns_for((0,1,2),False),allkeys):
    old=build_joint_summary(blocks,starts,ends,True,keys);new=build_fused_signed_summary(blocks,starts,ends,True,keys)
    self.assertEqual(old.logical_bytes,new.logical_bytes);self.assertEqual(new.build_macs*2,old.build_macs)
    self.assertEqual(set(old.blocks),set(new.blocks));self.assertEqual(tuple(old.patterns),tuple(new.patterns))
    for i in old.blocks:
     for field in ('source_ratio_max','anchor_quotient_max','valid'):self.assertTrue(np.array_equal(getattr(old.blocks[i],field),getattr(new.blocks[i],field)))
    truth=oracle(blocks,starts,ends,keys)
    for k in keys:
     self.assertTrue(np.all(old.patterns[k].astype(np.longdouble)>=truth[k]))
     self.assertTrue(np.all(new.patterns[k].astype(np.longdouble)>=truth[k]))
     worst=max(worst,float(np.max(np.abs(old.patterns[k].astype(np.float64)-new.patterns[k].astype(np.float64)))))
     checks+=len(starts)
    self.assertLess(new.build_bytes,old.build_bytes);self.assertLess(audited_joint_build_operation_bytes(64,4,len(new.blocks),len(keys),fused=True),audited_joint_build_operation_bytes(64,4,len(old.blocks),len(keys),fused=False))
  self.assertGreater(checks,6000);self.assertLess(worst,2e-6)

 def test_same_actual_inventory_source_receipts_and_cap(self):
  b,rng=make_bank(seed=2611,width=512,n=128,zones=8);c=b.pages[0].code;full=activation(b,c);ch=LocalPhaseChart.gaussian(b.layout,2,seed=19);req=[SequenceRequest(c,full,chart=ch,delta=[0.,0.],threshold=.6)]
  for i in range(24):
   q=HarmonicCode(b.layout,tuple(-v if j==i%3 else v for j,v in enumerate(c.fields)))if i%3==0 else c
   a=activation(b,q)if i%2 else activation(b,q,3)
   mask=(0,1,2)if i%4 else(1,2);zones=a.zones[::2]if i%5==0 else None
   req.append(SequenceRequest(q,a,chart=ch,delta=[.07*i,-.05*i],active=mask,zones=zones,threshold=.6 if i%2 else .2,limit=None if i%7==0 else 2))
  d=LocalReadingSession(b);truth=[d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=r.limit)for r in req]
  for cap in (2,8):
   old=RequestInventorySession(b,max_anchor_bytes=100000,group_size=64,max_patterns=cap);new=FusedRequestInventorySession(b,max_anchor_bytes=100000,group_size=64,max_patterns=cap)
   x=old.read_sequence(req,grouped_qualification=True);y=new.read_sequence(req,grouped_qualification=True)
   self.assertEqual(x.inventory_pattern_sha,y.inventory_pattern_sha);self.assertEqual(x.inventory_selected_patterns,y.inventory_selected_patterns)
   self.assertEqual(x.anchor_retained_bytes,y.anchor_retained_bytes);self.assertEqual(x.joint_summary_bytes,y.joint_summary_bytes)
   self.assertEqual(y.joint_build_macs*2,x.joint_build_macs);self.assertLess(y.joint_build_local_bytes,x.joint_build_local_bytes)
   self.assertEqual(x.inventory_preflight_stock_interactions,y.inventory_preflight_stock_interactions)
   for r,t,a,z in zip(req,truth,x.items,y.items):
    self.assertEqual(records(t),records(a.receipt));self.assertEqual(records(t),records(z.receipt))
    for k in ('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin'):self.assertEqual(getattr(t,k),getattr(z.receipt,k))
    if z.receipt.complete_local_threshold_set:
      t2=d.read(r.code,r.activation,chart=r.chart,delta=r.delta,active=r.active,zones=r.zones,threshold=r.threshold,limit=None);self.assertEqual(records(t2),records(z.receipt))
   self.assertFalse(hasattr(new,'_planned_patterns'));self.assertFalse(hasattr(new,'_joint'))
  # Same exact cap fallback with no pattern and empty first scope.
  from .slab_anchor_envelope import SlabAnchorSession
  needed=128*16*6+512*4+6*16+SlabAnchorSession(b,max_anchor_bytes=100000,group_size=64)._extra_anchor_bytes(tuple((i,16*i,16*(i+1))for i in range(8)),tuple(range(6)))
  s=FusedRequestInventorySession(b,max_anchor_bytes=needed,group_size=64);z=s.read_sequence(req)
  self.assertEqual(z.inventory_selected_patterns,0);self.assertEqual(z.joint_summary_bytes,0);self.assertTrue(all(records(t)==records(x.receipt)for t,x in zip(truth,z.items)))
  empty=b.plan(c,[0.]*8,[0.]*8,[.5]*4,8);z=s.read_sequence((SequenceRequest(c,empty),SequenceRequest(c,empty)))
  self.assertEqual(z.anchor_retained_bytes,0);self.assertEqual(z.inventory_selected_patterns,0)
  old=s.read_sequence(req[:2]);self.assertTrue(b.learn(full,Event(c.fingerprint,1000,full.zones[0],1,1,.95,True)))
  with self.assertRaises(ValueError):s.qualify_result(old.items[0].receipt,activation=full)
  with self.assertRaises(ValueError):s.read_sequence(req)
