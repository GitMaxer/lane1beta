import unittest,dataclasses
from test_experiment import LinearControl
from fiber import HOLD,ShadowLedger,pin
from experiment import cases,assess
from compression import storage_diagnostic,consolidated_cells
from isolated_snapshot import isolate
class SnapshotTests(unittest.TestCase):
    def test_isolation_and_exact_value(self):
        a,b=[LinearControl(s) for s in HOLD[:2]]
        raw=[cases(p.seed,p.src,p.run) for p in (a,b)];rows=[assess(x)for x in raw]
        ledger=ShadowLedger();self.assertTrue(ledger.admit(a.src,rows))
        primary={"rows":rows,"ledger":{"hold0":{"admitted":True,"shadow":ledger.lookup(a.src.witness)}}}
        storage=storage_diagnostic({"cases":raw},primary);value=consolidated_cells(primary,storage)
        snapshot=isolate(primary,storage);self.assertEqual(snapshot.read(),value);self.assertEqual(len(value["cells"]),2);self.assertFalse(snapshot.execution_permitted)
        old=pin(snapshot.read());next(iter(value["cells"].values()))["roles"][0]["packed"]["scale"][0]*=2
        self.assertNotEqual(pin(value),old);self.assertEqual(pin(snapshot.read()),old)
        external=snapshot.read();next(iter(external["cells"].values()))["roles"][0]["u"][0]+=1
        self.assertEqual(pin(snapshot.read()),old)
        with self.assertRaises(ValueError):dataclasses.replace(snapshot,payload=b"{}").read()
if __name__=="__main__":unittest.main()
