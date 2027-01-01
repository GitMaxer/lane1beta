import unittest,dataclasses,numpy as np
from ..hkb.superposition import Slot
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_compact_walsh_jan01.walsh import PairCache,exact_gram
from ..purple_shared_basis_jan01.codec import Policy,design,canonical
from ..purple_shared_basis_jan01.gate import SharedGate,match
from ..purple_shared_basis_jan01.world import make,operations
from .decoder import Layout,IntegerCache,Q
from .gate import IntegerGate
from .fast_gate import FastIntegerGate
class Tests(unittest.TestCase):
    def slots(self):
        return tuple(Slot(('lab','context-0',7,'sense','agent',f'x-{i}','patient'),sum(1<<j for j in (i,i+7,i+12)),'0'*64)for i in range(3))
    def test_exact_gram_both_widths(self):
        ss=self.slots()
        for w in (256,512):
            l=Layout.from_slots(ss,w,31);g=l.gram(PairCache(1<<20));a=design(ss,w,31)*np.sqrt(w)
            self.assertTrue(np.array_equal(g,np.rint(a.T@a).astype(np.int64)))
            old=exact_gram(l,PairCache(1<<20)).astype(np.int64);t=np.kron(np.eye(l.n,dtype=np.int64),np.array([[1,0],[0,1],[-1,-1]],dtype=np.int64))
            self.assertTrue(np.array_equal(g,t.T@old@t))
    def test_forward_adjoint_exact(self):
        ss=self.slots();rng=np.random.default_rng(42)
        for w in (256,512):
            l=Layout.from_slots(ss,w,31);x=rng.integers(-Q//2,Q//2,l.r,dtype=np.int64);a=np.rint(design(ss,w,31)*np.sqrt(w)).astype(np.int64);y=l.forward_int(x)
            self.assertTrue(np.array_equal(y,a@x));self.assertTrue(np.array_equal(l.adjoint_int(y),a.T@y))
    def test_integer_inverse_exact(self):
        rng=np.random.default_rng(43)
        for ss in (self.slots()[:1],self.slots()):
            for w in (256,512):
                c=IntegerCache(256<<10,64<<10);a,inv,cond=c.get(ss,w,31);x=rng.integers(-Q//2,Q//2,2*sum(s.mask.bit_count()for s in ss),dtype=np.int64).astype(float)/Q
                self.assertTrue(np.array_equal(inv@(a@x),x));self.assertLess(cond,32)
                if len(ss)==1:self.assertGreater(c.accounting()['direct_solves'],0)
    def test_corrupted_integer_spectrum_refusal(self):
        ss=self.slots();c=IntegerCache(256<<10,64<<10);a,inv,_=c.get(ss,256,31);x=np.arange(18,dtype=float)/Q;y=a@x;y[0]+=1/(Q*16)
        with self.assertRaises(ValueError):inv@y
    def test_noninteger_spectrum_refusal(self):
        ss=self.slots();c=IntegerCache(256<<10,64<<10);a,inv,_=c.get(ss,256,31);x=np.arange(18,dtype=float)/Q;y=a@x;y[0]+=.4/(Q*16)
        with self.assertRaises(ValueError):inv@y
    def test_workspace_cap(self):
        c=IntegerCache(256<<10,64<<10,work=1)
        with self.assertRaises(ValueError):c.get(self.slots(),512,31)
    def test_geometry_cache_tamper(self):
        c=IntegerCache(256<<10,64<<10);ss=self.slots();a,inv,_=c.get(ss,256,31);k=next(iter(c.entries));f=c.entries[k];raw=bytearray(f.lower);raw[0]^=1;c.entries[k]=dataclasses.replace(f,lower=bytes(raw));a,inv,_=c.get(ss,256,31)
        self.assertEqual(c.stats['invalid'],1);self.assertLessEqual(c.accounting()['bytes'],c.budget)
    def setup(self,cls,seed=24001,n=24):
        b,f,p,r=make(seed,n,'correlated');pol=Policy(('sense',),seed,'geo',True,lattice_bits=40)
        g=cls(b,pol,1<<30,512<<10,96<<10)if cls is not SharedGate else cls(b,pol,1<<30,2<<20)
        return g,f,p,r
    def test_same_numeric_carrier(self):
        a,f,p,r=self.setup(SharedGate);b,_,_,_=self.setup(IntegerGate);c,_,_,_=self.setup(FastIntegerGate)
        self.assertEqual(a.issued.source_seal,b.issued.source_seal);self.assertEqual(a.issued.source_seal,c.issued.source_seal)
        self.assertEqual(a.issued.generation,b.issued.generation);self.assertEqual(b.issued.generation,c.issued.generation)
        self.assertEqual(a.issued.memory.wire(),b.issued.memory.wire());self.assertEqual(b.issued.memory.wire(),c.issued.memory.wire())
        ks=tuple(key(w,p[w])for w in f);x=a.issued.read_batch(ks);y=b.issued.read_batch(ks);z=c.issued.read_batch(ks)
        self.assertEqual(x,y);self.assertEqual(y,z)
    def test_local_source_revision(self):
        g,f,p,r=self.setup(FastIntegerGate,24003);old=g.issued
        for _,op in operations(f,p,r,'correlated')[:3]:
            d=g.commit(g.prepare(g.issued,op));new=g.issue(g.build_candidate(d),d);self.assertTrue(new.current())
        self.assertFalse(old.current());ks=tuple(key(w,p[w])for w in f)
        for k,(s,v)in zip(ks,g.issued.read_batch(ks),strict=True):
            source=factual(g.owner,_probe(k)).paired
            if source.rows:self.assertEqual(s,'recovered');self.assertTrue(match(v,source,g.policy))
            else:self.assertIsNone(v)
    def test_omitted_slot_refusal(self):
        g,f,p,r=self.setup(FastIntegerGate,24005);old=g.issued;d=g.commit(g.prepare(old,operations(f,p,r,'correlated')[0][1]));m,stats=g.build_candidate(d)
        from ..purple_shared_basis_jan01.codec import Memory
        with self.assertRaises(ValueError):
            z=Memory.assemble(m.owner,m.policy,m.epoch,m.templates,m.pages[:-1]);g.issue((z,stats),d)
        self.assertIs(g.pending,d);self.assertFalse(old.current())
if __name__=='__main__':unittest.main()
