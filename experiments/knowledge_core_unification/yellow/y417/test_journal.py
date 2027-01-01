import json,tempfile,unittest
from pathlib import Path
from .journal import Journal
class Test(unittest.TestCase):
 def test_resume_exact_and_conflicting_replay(self):
    m=dict(owner='X',runtime_sha256='0'*64,protocol='p',provenance='archived_replay');keys=[('s','m1'),('s','m2')];r=dict(snapshot='X',physical_ticks=3,start_clock=10,end_clock=13,payload={'actual':1})
    with tempfile.TemporaryDirectory() as d:
        j=Journal(d,m,keys);self.assertTrue(j.append(keys[0],r));j=Journal(d,m,keys);self.assertFalse(j.append(keys[0],r));self.assertEqual(j.summary()['new_physical_ticks'],0);self.assertEqual(j.summary()['committed'],1)
        with self.assertRaises(ValueError):j.append(keys[0],dict(r,payload={'actual':2}))
        self.assertTrue(j.append(keys[1],r));self.assertTrue(j.summary()['complete']);self.assertEqual(j.summary()['observed_receipt_ticks'],6)
        p=Path(d)/'record-00000001.json';x=json.loads(p.read_text());x['record']['physical_ticks']=4;p.write_text(json.dumps(x))
        with self.assertRaises(ValueError):Journal(d,m,keys)
 def test_order_and_identity(self):
    m=dict(owner='X',runtime_sha256='0'*64,protocol='p',provenance='native_execution');keys=[('s','m1'),('s','m2')];r=dict(snapshot='X',physical_ticks=1,start_clock=10,end_clock=11,payload={})
    with tempfile.TemporaryDirectory() as d:
        j=Journal(d,m,keys)
        with self.assertRaises(ValueError):j.append(keys[1],r)
        with self.assertRaises(ValueError):j.append(keys[0],dict(r,snapshot='different'))
        j.append(keys[0],r);self.assertEqual(j.summary()['new_physical_ticks'],1)
        with self.assertRaises(ValueError):Journal(d,dict(m,owner='Y'),keys)
 def test_caller_mutation_does_not_change_durable_accounting(self):
    m=dict(owner='X',runtime_sha256='0'*64,protocol='p',provenance='archived_replay');keys=[('s','m')];r=dict(snapshot='X',physical_ticks=3,start_clock=10,end_clock=13,payload={'actual':1})
    with tempfile.TemporaryDirectory() as d:
        j=Journal(d,m,keys);j.append(keys[0],r);m['provenance']='native_execution';r['physical_ticks']=900;r['payload']['actual']=99
        self.assertEqual(j.summary()['new_physical_ticks'],0);self.assertEqual(j.summary()['observed_receipt_ticks'],3)
        fresh=dict(owner='X',runtime_sha256='0'*64,protocol='p',provenance='archived_replay')
        self.assertEqual(Journal(d,fresh,keys).summary(),j.summary())
    with tempfile.TemporaryDirectory() as d:
        with self.assertRaises(ValueError):Journal(d,fresh,['sm'])
if __name__=='__main__':unittest.main()
