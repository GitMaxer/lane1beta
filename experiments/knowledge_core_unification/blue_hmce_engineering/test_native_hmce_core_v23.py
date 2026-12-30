"""Owner-free policy, literal ledger and scope adversarial checks only."""
import argparse,os,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from native_hmce_core_v23 import *
import native_hmce_core_v23 as v
BASE=HERE.parents[3];REPO=BASE/'lane1-shared-md4';ASSETS=Path('/tmp/lane1-ask-assets')
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.runtime=PinnedNative(REPO,ASSETS)
 @classmethod
 def tearDownClass(cls):cls.runtime.close()
 def source(self,name,recipient,role,key,split='train',t=0,phase='B'):
  raw=(f'Dawn file: {name} sent a parcel to {recipient}. Give the {role} badge.'if t==0 else f'Night file: {recipient} received a parcel from {name}. Identify the {role} badge.').encode()
  return self.runtime.g11.Source(key,0,raw,split,phase,t)
 def roster(self):
  pairs=(('Alice','James'),('James','Alice'),('Sophie','Daniel'),('Daniel','Sophie'))
  return tuple(self.source(a,b,r,f'train-{i}-{r}')for i,(a,b)in enumerate(pairs)for r in ('sender','recipient'))+(self.source('Alice','Sophie','sender','held','heldout',1),self.source('Helen','Alice','sender','negative','negative',0))
 def test_no_default(self):
  self.assertFalse(Policy().enabled)
  for m in EXPERIMENTAL:
   with self.assertRaises(RuntimeError):Policy(enabled=True,source_mode=m)
  self.assertTrue(Policy(enabled=True,source_mode='factorized_adaptive',experimental=True).experimental)
  with self.assertRaises(RuntimeError):Kernel(self.runtime,None,self.roster(),emit=lambda x:None)
 def test_private_donor_module(self):
  a=load_private('run_g11.py');b=load_private('run_g11.py');self.assertIsNot(a,b);self.assertEqual(a.transport.__code__.co_code,b.transport.__code__.co_code)
  self.runtime.source.install(a);self.assertIsNot(a.literal,b.literal);self.assertIsNot(a,b);sys.modules.pop(a.__name__,None);sys.modules.pop(b.__name__,None)
 def test_literal_inventory_valid(self):
  r=self.roster();p=Policy(enabled=True);z=SourceInventory(r,self.runtime,p);self.assertEqual(len(z.train),8);self.assertEqual(z.known,frozenset(('Alice','James','Daniel','Sophie')));self.assertEqual(z.keys['held'],('observed_badge_role','sender','Alice'));self.assertNotIn(z.keys['negative'],z.train)
  a=SourceInventory(r,self.runtime,Policy(enabled=True,source_mode='factorized_adaptive',experimental=True));self.assertEqual(z.digest,a.digest)
  # supplied phase metadata cannot change source geometry/identity.
  S=self.runtime.g11.Source;s=r[0];changed=(S(s.source_id,s.revision,s.raw,s.split,'other',s.template),*r[1:]);self.assertEqual(SourceInventory(changed,self.runtime,p).digest,z.digest)
 def test_reject_duplicate_and_unwitnessed_sources(self):
  r=self.roster();p=Policy(enabled=True);S=self.runtime.g11.Source
  bad=(r+(r[0],),r+(self.source('Alice','Daniel','sender','wrong-held','negative'),),r+(self.source('Helen','Daniel','sender','foreign-held','heldout'),),r+(S('forged',0,b'unknown random input','train','B',0),),r+(S('wrapped',1,b'Dawn file: Alice sent a parcel to Daniel. Give the sender badge.','train','B',0),))
  for c in bad:
   with self.assertRaises(RuntimeError):SourceInventory(c,self.runtime,p)
 def test_receipt_source_occurrence_guards(self):
  # Isolated kernel internal fixture only, no Flat, no native output.
  k=Kernel.__new__(Kernel);k.policy=Policy(enabled=True,max_records=4);k._active=True;k._expect=('train-0-sender',);k._training=True;k._seen=[];k._head='0'*64;k._count=0;rows=[];k.sink=rows.append
  for r in (dict(stage='hmce_begin',source='held',train=True),dict(stage='hmce_begin',source='train-0-sender',train=False)):
   with self.assertRaises(RuntimeError):k._emit(r)
  k._emit(dict(stage='hmce_begin',source='train-0-sender',train=True));self.assertEqual(k._seen,['train-0-sender']);self.assertEqual(len(rows),1)
  with self.assertRaises(RuntimeError):k._emit(dict(stage='hmce_begin',source='train-0-sender',train=True))
  self.assertEqual(k._count,1);self.assertEqual(rows[0]['chain_sha'],k._head)
 def test_thread_and_quarantine(self):
  # Explicit owner-free internal binding fixture, no native read or W.
  k=Kernel.__new__(Kernel);k._closed=False;k._poisoned=False;k._thread=(os.getpid(),threading.get_ident(),v.task());k.runtime=self.runtime;k.core=object();k.policy=Policy(enabled=True);k.inventory=SourceInventory(self.roster(),self.runtime,k.policy);k.gate=SimpleNamespace(core=k.core);k._gate_ref=k.gate;k._scope_ref=self.runtime.g11.source_scope;k._cleanup_ref=self.runtime.g11.qualified_cleanup;k._charts={};k._charts_ref=k._charts;k._chart_ref=None
  inv=k.inventory;k._binding=(k.runtime,k.core,k.policy,inv,inv.sources,inv.by_id,inv.keys,k.policy.digest,inv.digest,k.runtime.g11,k.runtime.source,k.runtime.nr)
  with v._LEASE_LOCK:self.runtime._kernel_lease=k;v._CORE_LEASES[id(k.core)]=(k.core,k)
  try:
   k._own();q=[]
   def call():
    try:k._own()
    except RuntimeError:q.append(True)
   t=threading.Thread(target=call);t.start();t.join();self.assertEqual(q,[True])
   old=k.policy;k.policy=Policy(enabled=True,source_mode='stock')
   with self.assertRaises(RuntimeError):k._own()
   k.policy=old;old=k.core;k.core=object()
   with self.assertRaises(RuntimeError):k._own()
   k.core=old;old=k._charts;k._charts={}
   with self.assertRaises(RuntimeError):k._own()
   k._charts=old
   with self.assertRaises(RuntimeError):self.runtime.close()
   k._poisoned=True
   with self.assertRaises(RuntimeError):k._own()
  finally:k._release_lease()
 def test_persistent_core_quarantine(self):
  import gc,weakref
  class Disposable:pass
  a=Disposable();ident=id(a);q=weakref.ref(a)
  with v._LEASE_LOCK:self.assertFalse(v.quarantined(a))
  v.quarantine(a)
  with v._LEASE_LOCK:self.assertTrue(v.quarantined(a));self.assertFalse(v.quarantined(Disposable()))
  del a;gc.collect();self.assertIsNone(q())
  with v._LEASE_LOCK:self.assertNotIn(ident,v._POISONED_CORES)
if __name__=='__main__':unittest.main()
