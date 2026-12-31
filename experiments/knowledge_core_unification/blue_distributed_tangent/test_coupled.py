import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import HOME,PATHS,record,FACETS
from ..hkb.contract import LABELS
from ..hkb.lattice import Field
from .coupled_world import calibration,held,truth
from .coupled import freeze,read,chain
from .memory import TangentMemory
from .trajectory import lift

class CoupledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b,cls.maps,_=calibration(9671)
        cls.p=freeze(cls.b,HOME,("a","b"))
    def test_learned_pair_and_source_disjoint_cal(self):
        for op in self.p.operators:
            self.assertTrue(op.qualified)
            self.assertEqual(len(op.outputs),8)
            self.assertTrue(all(len(c.terms)==2 and c.cal_max<1e-10 for c in op.outputs))
        self.assertTrue(self.p.current() and self.p.content_current())
        self.assertFalse(any(o.qualified for o in freeze(self.b,HOME,("a","b"),max_terms=1).operators))
        self.assertFalse(any(o.qualified for o in freeze(self.b,HOME,("a","b"),shuffle_seed=71).operators))
    def test_held_mixtures_and_compositions(self):
        b,states,queries=held(9671,12)
        for width in (256,512):
            m=TangentMemory.acquire(b,("sense",),width=width)
            for who,q in queries.items():
                for path in PATHS:
                    status,facts,out=read(m,self.p,q,path)
                    self.assertEqual(status,"inferred");self.assertEqual(facts.evidence.status,"observed")
                    expected=truth(states[who],self.maps,path)
                    self.assertEqual(set(dict(out)),{LABELS[i] for i in expected})
                    for i,p in expected.items():np.testing.assert_allclose(dict(out)[LABELS[i]],p,atol=1e-10,rtol=0)
    def test_absence_propagates_through_couplings(self):
        # Remove a required source facet; no target that depends on it is invented.
        op=self.p.operators[0];missing=op.outputs[0].terms[0].source
        field=Field(tuple(sorted((i,0,(1/3,1/3,1/3)) for i in FACETS if i!=missing)))
        status,out=chain(self.p,*lift(field,256),(op.name,),256)
        self.assertIn(status,("partial","unsupported"))
        found=set(dict(out or ()))
        self.assertEqual(found,{LABELS[c.target] for c in op.outputs if all(t.source!=missing for t in c.terms)})
    def test_mutable_memory_frozen_couplings(self):
        b,states,q=held(9671,16);m=TangentMemory.acquire(b,("sense",))
        who="held-0";path=PATHS[0];status,_,before=read(m,self.p,q[who],path)
        self.assertEqual(status,"inferred")
        pin=self.p.digest;protected={k:read(m,self.p,v,path)[2] for k,v in q.items() if k!=who}
        state={i:tuple(np.roll(v,1)) for i,v in states[who].items()}
        record(b,"obs-"+who,who,state,1)
        self.assertEqual(read(m,self.p,q[who],path)[0],"stale")
        m=m.refresh();status,_,after=read(m,self.p,q[who],path)
        self.assertEqual(status,"inferred");self.assertNotEqual(before,after)
        self.assertEqual(self.p.digest,pin)
        for i,v in truth(state,self.maps,path).items():np.testing.assert_allclose(dict(after)[LABELS[i]],v,atol=1e-10)
        for k,r in protected.items():np.testing.assert_allclose([v for _,v in read(m,self.p,q[k],path)[2]],[v for _,v in r],atol=1e-10,rtol=0)
    def test_program_content_and_stale(self):
        z,mask=lift(Field(tuple(sorted((i,0,(.2,.3,.5)) for i in FACETS))),256)
        bad=replace(self.p,operators=tuple(reversed(self.p.operators)))
        self.assertEqual(chain(bad,z,mask,("a",),256)[0],"stale")
        self.assertEqual(chain(self.p,z,mask,("unknown",),256)[0],"unknown_relation")
    def test_no_inverse_claim(self):
        self.assertFalse(hasattr(self.p,"inverse"))

if __name__=="__main__":unittest.main()
