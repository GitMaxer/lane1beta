import unittest
import numpy as np
from .geometry import D, Geometry, Typed64, basis
from .memory import MemoryBank, Prototype

def matrix(spec,w,known,level=31):
    l=np.where(known,level,-1).astype(np.int16)
    return Typed64(spec,l,np.where(known[:,None],w,0.),np.where(known,.8,0.),known)

class CascadeCertificateTests(unittest.TestCase):
    def test_confident_wrong_shortlist_is_corrected(self):
        spec=Geometry(7,'simplex');b,_=basis(spec)
        known=np.arange(D)<8;center=np.ones((D,7))/7
        q=matrix(spec,center,known)
        values=[('true',.03,0.)]
        values.extend((f'decoy{i}',.001*(i+1),-.12-.02*i) for i in range(8))
        protos=[Prototype(name,matrix(spec,center+c*b[:,0]+f*b[:,5],known),known.astype(np.int16)) for name,c,f in values]
        bank=MemoryBank(spec,protos)
        base=bank.route(q,mode='512');cascade=bank.route(q,mode='cascade',top_k=8)
        self.assertEqual(base.candidate,'true')
        self.assertEqual(cascade.candidate,base.candidate)
        self.assertEqual(cascade.hits[:2],base.hits[:2]);self.assertEqual(cascade.fine_count,9)

    def test_cascade_matches_exhaustive_with_masks_and_ties(self):
        rng=np.random.default_rng(814019)
        for k in (3,5,7):
            for topology in ('simplex','ordinal','regional'):
                spec=Geometry(k,topology)
                def obs():
                    known=rng.random(D)<.35
                    return matrix(spec,rng.dirichlet(np.ones(k),D),known,int(rng.integers(0,64)))
                protos=[]
                for i in range(48):
                    m=obs();protos.append(Prototype(str(i),m,m.known.astype(np.int16)))
                protos.append(Prototype('tie',protos[0].matrix,protos[0].support))
                bank=MemoryBank(spec,protos)
                queries=[protos[0].matrix]+[obs() for _ in range(12)]
                for q in queries:
                    full=bank.route(q,mode='512',min_facets=1)
                    for n in (1,8,48):
                        r=bank.route(q,mode='cascade',top_k=n,min_facets=1)
                        self.assertEqual((r.status,r.candidate),(full.status,full.candidate))
                        self.assertEqual(r.hits[:2],full.hits[:2])
                        self.assertLessEqual(r.fine_count,len(protos))
                blank=matrix(spec,np.ones((D,k))/k,np.zeros(D,dtype=bool))
                self.assertEqual(bank.route(blank,mode='cascade').status,'no_overlap')
