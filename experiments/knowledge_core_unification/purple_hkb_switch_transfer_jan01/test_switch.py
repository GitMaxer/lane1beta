"""Small actual receipt regression independent of full transfer benchmark."""
import unittest
from dataclasses import replace
import numpy as np
from ..hkb.contract import Observation
from ..purple_hkb_deep_law_jan01.histories import World
from ..purple_hkb_transfer_prior_jan01.fixture import family,variant,authored
from ..purple_hkb_mixed_transfer_jan01.fixture import build_mixed,MAPS
from ..purple_hkb_packed_domains_jan01.domains import slot,stamps
from .bench import packets,revised
class Switch(unittest.TestCase):
    def test_revision_exact_identity(self):
        w=World(281991);a=variant(w,family(281995),"related");b=variant(w,family(281997),"related")
        s=authored(w,w.fit[0],a,"related","fit");z=revised(w,s,b,"related")
        self.assertEqual((s.tag,s.ids,s.cell,s.partition),(z.tag,z.ids,z.cell,z.partition))
        self.assertEqual(s.states[:3],z.states[:3]);self.assertEqual({k:v for k,v in s.states[3].items()if k!=8},{k:v for k,v in z.states[3].items()if k!=8})
        self.assertNotEqual(s.states[3][8],z.states[3][8])
    def test_delayed_independent_source_revision(self):
        a,b=family(281993),family(281995);z=build_mixed(281997,a,b,MAPS[0]);i=0
        target=z.gate;guard=z.guard;old=stamps(target.tape);oldg=stamps(guard.tape)
        ops=packets(z.w,z.fit,i,variant(z.w,b,"related"),"related",f"w{z.w.seed}-fit",1)
        self.assertEqual(len(ops),16)
        for op in ops:
            row=Observation.parse(op.packet,target.owner.parameters)
            self.assertEqual(op.expected_prior,0);self.assertEqual(row.revision,1)
            self.assertIn(row.source,target.owner._active)
            self.assertNotIn(row.source,guard.owner._active)
        state=target.tape.state;token=target.tape.token;epoch=target.owner._atlas.epoch
        bad=[ops[0],replace(ops[1],expected_prior=99)]
        with self.assertRaises(ValueError):target.transact(bad)
        self.assertIs(target.tape.state,state);self.assertIs(target.tape.token,token)
        self.assertEqual(target.owner._atlas.epoch,epoch);self.assertEqual(stamps(target.tape),old)
        self.assertEqual(stamps(guard.tape),oldg)
        target.transact(ops);new=stamps(target.tape)
        self.assertNotEqual(new[i],old[i]);self.assertEqual(new[1:],old[1:]);self.assertEqual(stamps(guard.tape),oldg)
        self.assertTrue(target.tape.current()and guard.tape.current())
        original=packets(z.w,z.fit,i,variant(z.w,a,"related"),"related",f"w{z.w.seed}-fit",2)
        target.transact(original)
        self.assertNotEqual(stamps(target.tape)[i],old[i]) # ABA source provenance
        self.assertEqual(stamps(target.tape)[1:],old[1:])
if __name__=="__main__":unittest.main()
