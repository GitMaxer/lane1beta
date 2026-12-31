import unittest
import numpy as np
from .local_readout import fresh,fit,choose,WINDOWS
from ..vsa2_stage8.acquisition import dataset,phase_field,key_field
class LocalReadout(unittest.TestCase):
    def test_independent_held_compositions(self):
        fitset=[d for d in dataset() if d.row.split in ('fit','cal')]
        held=fresh();seen={(d.row.predicate,d.row.sense,d.phase) for d in fitset}
        self.assertEqual(len(held),36)
        self.assertEqual(sum(d.unseen_pair for d in held),9)
        self.assertFalse({d.row.text for d in held}&{d.row.text for d in dataset()})
        self.assertTrue(all((d.row.predicate,d.row.sense,d.phase) not in seen for d in held if d.unseen_pair))
    def test_choose_only_calibration_and_unknown_refusal(self):
        rng=np.random.default_rng(42);fields=[phase_field('archive'),phase_field('current'),None]
        def obs(j):
            a=np.eye(64)[j];b=np.zeros(768)
            return {w:(a if w=='head3' else rng.normal(size=64)*.01,b) for w in WINDOWS}
        fit_rows=[(obs(j),f) for j,f in enumerate(fields) for i in range(3)]
        cal=[(obs(j),f) for j,f in enumerate(fields) for i in range(2)]
        model=choose(fit_rows,cal,'native',True)
        self.assertEqual(model.window,'head3')
        self.assertEqual(key_field(model.read(obs(0))),key_field(fields[0]))
        self.assertIsNone(model.read(obs(2)))
        self.assertFalse(model.x.flags.writeable);self.assertFalse(model.alpha.flags.writeable)
if __name__=='__main__':unittest.main()
