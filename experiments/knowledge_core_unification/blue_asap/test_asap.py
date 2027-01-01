import unittest
from unittest.mock import patch
import numpy as np
try:
    from . import asap as _asap
except ImportError:
    import asap as _asap
from importlib import import_module
event,fit,policy,evidence,feature,chemical_gate,aggregate,NOPS=(_asap.event,_asap.fit,_asap.policy,_asap.evidence,_asap.feature,_asap.chemical_gate,_asap.aggregate,_asap.NOPS)

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.fixed=fit([event(709,i,'fit') for i in range(40)])
        cls.events=[event(710,i,'held') for i in range(24)]
    def test_equal_budgets_and_depth(self):
        for arm in ('fixed2','fixedop2','fixedrandom2','random','random_depth','adaptive_depth','adaptive_op'):
            rows=policy(self.w,self.fixed,self.events,arm,.04,True)
            self.assertEqual(sum(r['ticks'] for r in rows),48)
            self.assertTrue(all(1<=r['ticks']<=3 for r in rows))
    def test_no_hidden_target_read_in_decision(self):
        changed=[e[:3]+((e[3]+1)%8,)+e[4:] for e in self.events]
        # With actual observable stream fixed, counterfactual evaluation targets
        # can change utility labels but must never change inference actions.
        def obs(ev,z,a,d):
            return z+np.eye(8)[a]
        with patch.object(_asap,'evidence',obs):
            for arm in ('adaptive_depth','adaptive_op','fixedop2'):
                left=policy(self.w,self.fixed,self.events,arm,.04,True)
                right=policy(self.w,self.fixed,changed,arm,.04,True)
                self.assertEqual([r['actions'] for r in left],[r['actions'] for r in right])
    def test_chemistry_not_evidence(self):
        e=self.events[0];changed=e[:-1]+(np.ones(4),)
        for a in range(NOPS):
            np.testing.assert_array_equal(evidence(e,e[7],a,1),evidence(changed,e[7],a,1))
        self.assertNotEqual(chemical_gate(e[-1]),chemical_gate(changed[-1]))
    def test_state_carries_previous_pass(self):
        e=self.events[0]
        a=evidence(e,e[7],0,1)
        b=evidence(e,a,1,2)
        b_reset=evidence(e,e[7],1,2)
        self.assertFalse(np.array_equal(a,b))
        self.assertFalse(np.array_equal(b,b_reset))
        self.assertFalse(np.array_equal(feature(e[6],a,(0,)),feature(e[6],a,(1,))))
    def test_reproducibility(self):
        a=policy(self.w,self.fixed,self.events,'adaptive_op')
        b=policy(self.w,self.fixed,self.events,'adaptive_op')
        self.assertEqual(a,b)
if __name__=='__main__': unittest.main()

