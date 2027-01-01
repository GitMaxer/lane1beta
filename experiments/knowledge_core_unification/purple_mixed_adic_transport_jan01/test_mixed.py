import os,unittest,random,itertools
from dataclasses import replace
from ..purple_integer_issued_query_jan01.world import make,operations
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_compact_relational_cue_jan01.world import write_packet
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..hkb.lattice import Field
from ..hkb.hybrid_benchmark import key
from ..purple_direct_transport_jan01.gate import TransportGate as Prior
from ..purple_native_adic_source_jan01.memory import TransportMemory
from ..purple_transport_memory_jan01.test_transport import original_wire,raw_count
from .gate import TransportGate
from .read import Reader,TOTAL
from .planner import choose_indices,Meta,RESERVE
class Arithmetic(unittest.TestCase):
 def test_bounded_knapsack_matches_bruteforce(self):
    rng=random.Random(44)
    for n in range(1,11):
     for _ in range(20):
        costs=[rng.randrange(0,12)for _ in range(n)];u=[rng.randrange(1,20)for _ in range(n)];r=[rng.randrange(2)for _ in range(n)];cap=rng.randrange(0,30)
        s,_,_=choose_indices(costs,u,r,cap);self.assertLessEqual(sum(costs[i]for i in s),cap)
        best=max(sum(u[i]for i in range(n)if mask>>i&1)for mask in range(1<<n)if sum(costs[i]for i in range(n)if mask>>i&1)<=cap)
        self.assertEqual(sum(u[i]for i in s),best);self.assertEqual(s,choose_indices(costs,u,r,cap)[0])
 def test_greedy_and_pending_bounded(self):
    s,m,_=choose_indices([1000]*100,[i+1 for i in range(100)],[False]*100,12345);self.assertEqual(m,'bounded_greedy');self.assertEqual(len(s),12);self.assertLessEqual(sum(1000 for _ in s),12345);self.assertEqual(choose_indices([1],[1],[False],-1)[1],'min_pending')
@unittest.skipUnless(all(os.environ.get(k)for k in('PURPLE_GRAM_LIB','PURPLE_PACKED_LIB','PURPLE_STREAM_WALSH_LIB','PURPLE_ADIC_PLAN_LIB','PURPLE_ADIC_COMPILE_LIB','PURPLE_ADIC_ENCODE_LIB')),'explicit trusted native candidates')
class Tests(unittest.TestCase):
 def make(self,seed=27811,n=48,regime='repeated',c=24,cap=4<<20,mixed=True):
    o,f,p,r=make(seed,n,regime,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);g=TransportGate(o,pol,cap,'adic',mixed=mixed);return g,f,p,r
 def test_actual_same_cap_hot_retained_exact_acquisition(self):
    seed=27811;n=128;reg='unstructured';c=64;o,*_=make(seed,n,reg,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);v=Prior(o,pol,4<<20,'geo',read_mode='bitset');cap=v.allocation()['combined']+2048
    aa=[]
    for mixed in (False,True):
        g,f,p,r0=self.make(seed,n,reg,c,cap,mixed);r=Reader(g);old=g.issued;n0=len(g.owner._journal);hot=max(old.pages,key=lambda p:p.width).slots[0].key
        for _ in range(16):self.assertEqual(r.read_batch(old,(hot,))[0][0],'recovered')
        ids=list(f);loc=p[ids[3]];small=Field(tuple(f[ids[3]].rows[:14]));ops=tuple(Write(write_packet('spare',z,small,loc,0),None)for z in ('red','blue'));u=r.controlled(lambda:g.write(ops));self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n0,2);self.assertFalse(old.current());self.assertLessEqual(g.allocation()['combined'],cap)
        ks=tuple(g.issued.memory._index);out=r.read_batch(g.issued,ks);self.assertTrue(all(s=='recovered'for s,_ in out));self.assertEqual(len(out),129);self.assertEqual(raw_count(g),0);self.assertLessEqual(r.accounting()['combined_aux_charged'],TOTAL)
        if mixed:
            self.assertGreater(g.issued.metrics['planner_demotions'],0);self.assertGreater(g.issued.memory.allocation()['kinds'].get('outer3',0),0);self.assertEqual(g.issued.metrics['planner_heat_fast'],g.issued.metrics['planner_heat_total']);self.assertGreater(g.issued.metrics['planner_heat_total'],0)
        aa.append((g,out))
    self.assertEqual(aa[0][1],aa[1][1]);self.assertEqual(original_wire(aa[0][0].issued),original_wire(aa[1][0].issued));self.assertEqual(aa[0][0].owner.dumps(),aa[1][0].owner.dumps())
 def test_source_only_epoch_retires_old_and_no_replay(self):
    g,f,p,r0=self.make();r=Reader(g);old=g.issued;n=len(g.owner._journal);ops=next(o for name,o in operations(f,p,r0)if name=='weak_witness');c=r.controlled(lambda:g.write(ops));self.assertEqual(c.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops));self.assertEqual(g.issued.generation,old.generation);self.assertNotEqual(g.issued.transport_root,old.transport_root);self.assertFalse(old.current())
 def test_tight_min_pending_no_extra_source_replay(self):
    g,f,p,r0=self.make(mixed=False);cap=g.allocation()['combined'];a,*_=self.make(cap=cap,mixed=True);r=Reader(a);old=a.issued;n=len(a.owner._journal);ops=next(o for name,o in operations(f,p,r0)if name=='weak_witness');u=r.controlled(lambda:a.write(ops));self.assertEqual(u.status,'source_committed_memory_pending');self.assertEqual(r.read_batch(old,(old.pages[0].slots[0].key,)),(('stale_or_pending',None),));self.assertEqual(len(a.owner._journal)-n,len(ops));v=r.controlled(a.resume);self.assertEqual(v.status,u.status);self.assertEqual(len(a.owner._journal)-n,len(ops));self.assertEqual(a.combined_budget,cap)
 def test_mixed_checkpoint_exact_and_metadata_not_authority(self):
    g,*_=self.make();r=Reader(g);ks=(g.issued.pages[0].slots[0].key,);self.assertEqual(r.read_batch(g.issued,ks)[0][0],'recovered');self.assertGreater(len(g.meta.demand),0)
    o=type(g.owner).loads(g.owner.dumps());q=TransportGate.restore_wire(o,g.issued.memory.wire(),g.combined_budget,'adic',mixed=True);self.assertFalse(q.meta.demand);self.assertFalse(q.meta.sizes);self.assertEqual(q.issued.memory.wire(),g.issued.memory.wire());self.assertEqual(original_wire(q.issued),original_wire(g.issued));self.assertEqual(raw_count(q),0)
 def test_corrupt_size_projection_cannot_issue_wrong_cap(self):
    seed=27817;n=128;reg='unstructured';c=64;o,*_=make(seed,n,reg,c);pol=Policy(('sense',),seed,'geo',True,lattice_bits=40);v=Prior(o,pol,4<<20,'geo',read_mode='bitset');cap=v.allocation()['combined']+2048;g,f,p,r0=self.make(seed,n,reg,c,cap,True);r=Reader(g);old=g.issued
    # Corrupt planned minimum size but retain existing fast descriptor match.
    for k,v in list(g.meta.sizes.items()):
        g.meta.sizes[k]=((v[0][0],max(0,v[0][1]-100)),v[1])
    ids=list(f);loc=p[ids[3]];small=Field(tuple(f[ids[3]].rows[:14]));ops=tuple(Write(write_packet('spare',z,small,loc,0),None)for z in ('red','blue'));n0=len(g.owner._journal);u=r.controlled(lambda:g.write(ops))
    self.assertFalse(old.current());self.assertEqual(len(g.owner._journal)-n0,2)
    if u.status=='source_and_memory_current':
        # Recomputed metadata may repair itself; only exact current and hard cap permissible.
        self.assertLessEqual(g.allocation()['combined'],cap);self.assertEqual(len(g.issued.memory._index),129);self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(g.issued,tuple(g.issued.memory._index))))
    else:self.assertEqual(u.status,'source_committed_memory_pending');self.assertIsNotNone(g.pending)
 def test_bounded_demand_and_sizes_metadata(self):
    g,*_=self.make(n=128,regime='unstructured',c=64);r=Reader(g);ks=tuple(g.issued.memory._index)
    for i in range(0,len(ks),8):self.assertTrue(all(s=='recovered'for s,_ in r.read_batch(g.issued,ks[i:i+8])))
    self.assertLessEqual(g.meta.actual(),RESERVE);self.assertLessEqual(r.accounting()['combined_aux_charged'],TOTAL);self.assertTrue(all(type(k)is bytes and len(k)==32 for k in g.meta.demand));self.assertTrue(all(type(v)is tuple and all(type(x[0])is str and type(x[1])is int for x in v)for v in g.meta.sizes.values()))
 def test_new_page_proof_forgery_refused(self):
    g,f,p,r0=self.make();r=Reader(g);old=g.issued;ops=next(op for name,op in operations(f,p,r0)if name=='revision');n=len(g.owner._journal)
    def attack():
        d=g.commit(g.prepare(old,ops));g.consume();m,s=g.build_candidate(d);oldids={id(p)for p in old.pages};badp=next(p for p in m.pages if id(p)not in oldids and p.kind!='original');bad=replace(badp,proof_pin='0'*64);bm=TransportMemory.assemble(m.owner,m.policy,m.epoch,m.templates,tuple(bad if p0 is badp else p0 for p0 in m.pages));self.assertTrue(bm.content_current())
        with self.assertRaises(ValueError):g.issue((bm,s),d)
        self.assertIs(g.pending,d);self.assertFalse(old.current());return g.resume()
    u=r.controlled(attack);self.assertEqual(u.status,'source_and_memory_current');self.assertEqual(len(g.owner._journal)-n,len(ops))
if __name__=='__main__':unittest.main()
