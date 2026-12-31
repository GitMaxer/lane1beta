import unittest,json
from hashlib import sha256
from .test_role_frame_chart import RoleFrameTests
from .role_frame_owner import RoleFrameOwner,_dump

class RoleOwnerTests(unittest.TestCase):
    def test_exact_restore_and_rehashed_role_forgery(self):
        k,fit,cal=RoleFrameTests().fixture();a=RoleFrameOwner(k,fit,cal)
        b=RoleFrameOwner.restore(a.snapshot(),expected_digest=a.digest())
        self.assertEqual(a.snapshot(),b.snapshot())
        self.assertEqual(a.chart.digest(),b.chart.digest())
        doc=json.loads(a.snapshot());doc["payload"]["qualified"][0][1]=0
        doc["sha256"]=sha256(_dump(doc["payload"]).encode()).hexdigest()
        with self.assertRaises(ValueError):RoleFrameOwner.restore(_dump(doc))
        with self.assertRaises(ValueError):RoleFrameOwner.restore(a.snapshot(),expected_digest="a"*64)
