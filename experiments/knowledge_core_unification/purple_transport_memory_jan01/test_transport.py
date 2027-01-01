import os,unittest,types,gc
from types import MappingProxyType
from dataclasses import replace
import numpy as np
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy,Memory,Page
from ..purple_persistent_shared_jan01.body import Body
from ..purple_incremental_factor_jan01.world import schedule
from ..purple_vector_capture_jan01.write import Writer
from ..purple_vector_lattice_jan01.read import Geo,Flat
from .memory import TransportMemory,TransportPage
from .gate import TransportGate,inventory
from .read import Reader,TOTAL

def original_wire(x):
    m=x.memory;pages=tuple(p.restore(m.policy,m.templates)for p in m.pages);old=Memory.assemble(m.owner,m.policy,m.epoch,m.templates,pages);assert old.generation==m.generation;return old.wire()
def raw_count(root):
    seen=set();count=0;todo=[root]
    while todo:
        x=todo.pop()
        if id(x)in seen or isinstance(x,(type,types.ModuleType,types.FunctionType,types.MethodType,types.CodeType,types.BuiltinFunctionType,str,bytes,int,float,bool,type(None),np.ndarray)):continue
        seen.add(id(x))
        if type(x)in(Page,Memory):count+=1
        if isinstance(x,dict):todo.extend(x.keys());todo.extend(x.values())
        elif isinstance(x,(tuple,list,set,frozenset)):todo.extend(x)
        elif isinstance(x,MappingProxyType):todo.extend(gc.get_referents(x))
        else:
            if hasattr(x,'__dict__'):todo.append(vars(x))
            for c in type(x).__mro__:
                slots=getattr(c,'__slots__',())
                if type(slots)is str:slots=(slots,)
                todo.extend(getattr(x,k)for k in slots if k not in('__dict__','__weakref__')and hasattr(x,k))
    return count
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27111,carrier='geo',method=None,n=48,regime='repeated',c=24,cap=4<<20):
  o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,carrier,True,lattice_bits=40);g=TransportGate(o,pol,cap,method or('geo'if carrier=='geo'else'generic'),cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0);return g,f,p,r
 def test_sole_numeric_memory_no_raw_copy(self):
  g,*_=self.make();self.assertEqual(raw_count(g),0);self.assertTrue(all(type(p)is TransportPage for p in g.issued.pages));self.assertEqual(len(g.issued.memory.wire()),g.issued.memory.allocation()['total']);self.assertGreater(g.issued.memory.allocation()['kinds'].get('outer3',0),0)
 def test_exact_wire_restore_and_source(self):
  for carrier in ('flat','geo'):
   g,*_=self.make(carrier=carrier);o=type(g.owner).loads(g.owner.dumps());r=TransportGate.restore_wire(o,g.issued.memory.wire(),g.combined_budget,g.method,cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0);self.assertEqual(r.issued.memory.wire(),g.issued.memory.wire());self.assertEqual(r.issued.source_seal,g.issued.source_seal);self.assertEqual(r.owner.dumps(),g.owner.dumps());ks=tuple(g.issued.memory._index);self.assertEqual(r.issued.read_batch(ks),g.issued.read_batch(ks));self.assertEqual(raw_count(r),0)
 def test_corrupted_wire_refused(self):
  g,*_=self.make();v=g.issued.memory.wire();bad=bytearray(v);bad[-1]^=1;o=type(g.owner).loads(g.owner.dumps())
  with self.assertRaises((ValueError,TypeError)):TransportGate.restore_wire(o,bytes(bad),g.combined_budget,g.method)
 def test_actual_packet_mutation_current_refused(self):
  g,*_=self.make();x=g.issued;p=x.pages[0];old=p.packet
  try:object.__setattr__(p,'packet',b'x'+old[1:]);self.assertFalse(x.current());self.assertTrue(all(s=='stale_or_pending'for s,_ in x.read_batch((p.slots[0].key,))))
  finally:object.__setattr__(p,'packet',old)
 def test_hard_cap_method_immutability(self):
  g,*_=self.make();x=g.issued;g.combined_budget+=1;self.assertFalse(x.current());g.combined_budget-=1;g.method='raw';self.assertFalse(x.current());g.method='geo';self.assertTrue(x.current())
 def test_actual_compatible_geo_flat_parity_and_old_pins(self):
  for carrier in ('flat','geo'):
   seed=27113;g,f,p,r=self.make(seed=seed,carrier=carrier);o,*_=make(seed,48,'repeated',24);b=Body.open(o,g.policy,4<<20,cache_budget=TOTAL if carrier=='geo'else 0,pair_budget=0,share_metadata=True);w=Writer(b);rd=Reader(g,32)if carrier=='geo'else None;orig=Geo(b.gate,32)if carrier=='geo'else Flat(b.gate)
   self.assertEqual(original_wire(g.issued),b.gate.issued.memory.wire())
   for name,k,ops in schedule(f,p,r)[:5]:
    old=g.issued;pins={id(p):p.pin for p in old.pages};n=len(g.owner._journal);x=rd.controlled(lambda:g.write(ops))if rd else g.write(ops);y=orig.controlled(lambda:w.write(ops))if carrier=='geo'else w.write(ops);self.assertEqual(x.status,y.status);self.assertEqual(x.status,'source_and_memory_current');self.assertEqual(g.owner.dumps(),b.owner.dumps());self.assertEqual(g.issued.source_seal,b.gate.issued.source_seal);self.assertEqual(g.issued.generation,b.gate.issued.generation);self.assertEqual(original_wire(g.issued),b.gate.issued.memory.wire());self.assertEqual(len(g.owner._journal)-n,len(ops));self.assertFalse(old.current());self.assertTrue(all(p.pin==pins[id(p)]for p in g.issued.pages if id(p)in pins));self.assertEqual(raw_count(g),0)
    ks=tuple(g.issued.memory._index);self.assertEqual(rd.read_batch(g.issued,ks)if rd else g.issued.read_batch(ks),orig.read_batch(b.gate.issued,ks))
   self.assertEqual(g.stats['commit_calls'],5);self.assertEqual(g.stats['closures'],5);self.assertEqual(g.stats['issue_calls'],5)
   if rd:self.assertLessEqual(rd.pool.accounting()['actual_aux_heap'],TOTAL)
 def test_pending_same_cap_no_replay(self):
  a,f,p,r=self.make();cap=a.allocation()['combined'];g,_,_,_=self.make(cap=cap);rd=Reader(g,32);old=g.issued;ops=next(o for n,o in operations(f,p,r)if n=='weak_witness');n=len(g.owner._journal);u=rd.controlled(lambda:g.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertFalse(old.current());self.assertEqual(len(g.owner._journal)-n,len(ops));v=rd.controlled(g.resume);self.assertEqual(v.status,u.status);self.assertEqual(len(g.owner._journal)-n,len(ops));self.assertEqual(g.stats['commit_calls'],1);self.assertEqual(raw_count(g),0)
 def test_complete_source_inventory_omission_refused(self):
  g,f,p,r=self.make();ops=next(o for n,o in operations(f,p,r)if n=='weak_witness');d=g.commit(g.prepare(g.issued,ops));g.consume();m,s=g.build_candidate(d)
  with self.assertRaises(ValueError):
   bad=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,m.pages[:-1]);g.issue((bad,s),d)
  self.assertIs(g.pending,d);self.assertFalse(g.issued.current())
 def test_source_cap_recovery_same_immutable_cap(self):
  seed=27117;n=128;carrier='geo';o,f,p,r=make(seed,n,'unstructured',64);pol=Policy(('sense',),seed,carrier,True,lattice_bits=40);b0=Body.open(o,pol,4<<20,cache_budget=TOTAL,pair_budget=0,share_metadata=True);cap=b0.gate.allocation()['combined'];o,*_=make(seed,n,'unstructured',64);b=Body.open(o,pol,cap,cache_budget=TOTAL,pair_budget=0,share_metadata=True);g,_,_,_=self.make(seed=seed,carrier=carrier,n=n,regime='unstructured',c=64,cap=cap);self.assertLess(g.allocation()['combined'],cap)
  ops=next(o for n,o in operations(f,p,r)if n=='weak_witness');x=b.write(ops);y=g.write(ops);self.assertEqual(x.status,'source_committed_memory_pending');self.assertEqual(y.status,'source_and_memory_current');self.assertEqual(b.owner.dumps(),g.owner.dumps());self.assertEqual(g.combined_budget,b.gate.combined_budget);self.assertLessEqual(g.allocation()['combined'],cap);self.assertTrue(g.issued.current())
if __name__=='__main__':unittest.main()
