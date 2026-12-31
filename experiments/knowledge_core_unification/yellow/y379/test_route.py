import unittest
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y350.relation import world,key,CONTEXT
from .route import StrictRoute
class Tests(unittest.TestCase):
    def test_independent_context_source_and_multiplicity(self):
        body,_,_,names,_,_=world(24715);mem=HKB.acquire(body,('sense',),width=256,seed=24715)
        source={};context={c:[] for c in CONTEXT};names=names[:2]
        for j,s in enumerate(names):
            for i,c in enumerate(CONTEXT):
                forms=[[1,20,30+j,90,100+i,3],[2,20,30+j,90,100+i,4]]
                context[c]+=forms
                if c=='A':source[s]=forms
        r=StrictRoute(mem,source,context)
        self.assertEqual(r.route([2,20,30,90,103,3])[0],key(names[0],'D'))
        self.assertIsNone(r.route([2,20,30,50,20,31,90,103,3]))
        self.assertIsNone(r.route([2,20,99,50,20,31,90,103,3]))
        self.assertIsNone(r.route([2,20,30,90,105,50,90,103,3]))
if __name__=='__main__':unittest.main()
