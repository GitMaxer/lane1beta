"""Pure Wave77 matched-clock and no silent mismatch contracts."""
import copy
import unittest
from ziwago.organism.origin_transport import clock_match
from ziwago.organism.retention_aging import aging_scope,current_aging_scope
from types import SimpleNamespace as NS


class TransportContracts(unittest.TestCase):
    def test_requires_matching_actual_clock_law_and_endpoint(self):
        a={"start_tick":10,"end_tick":14,"columns":[{"column_id":0,"contacts":2,"calls":4,
            "law_sha256":"a","reference_sha256":"b","intact":2,"reversed":0}]}
        b=copy.deepcopy(a);b["columns"][0].update(intact=0,reversed=2)
        self.assertTrue(clock_match(a,b))
        for key in ("law_sha256","reference_sha256","calls","contacts","column_id"):
            c=copy.deepcopy(b);c["columns"][0][key]="mismatch"
            self.assertFalse(clock_match(a,c))
        c=copy.deepcopy(b);c["end_tick"]+=1
        self.assertFalse(clock_match(a,c))
        self.assertFalse(clock_match(a,None))

    def test_nonselective_scope_rejects_transport(self):
        core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
                chemistry=NS(is_awake=True,tick=1))
        with self.assertRaises(RuntimeError):
            with aging_scope(core,"stock",ticks=4,origin_transport=object()):pass
        self.assertIsNone(current_aging_scope())
