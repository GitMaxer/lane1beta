import unittest
from hashlib import sha256
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import HOME,ROLES,report
from ..hkb.contract import decode,encode
from ..global_merge.experience_core import ExperienceCore
from .mention_grounding import Ledger,ObservedMention
from .predicate_grounding import fingerprint,code

class MentionLedgerTests(unittest.TestCase):
    def test_exact_receipt_identity_recovery_conflict_restore(self):
        for width in (256,512):
            core=ExperienceCore(KnowledgeBody("mention-test",("a","b","sensor"),{"sense":ROLES}),
                                "mention",scope=HOME[0])
            state={8:(1.,0.,0.)}
            p1,p2=core.revise(tuple(report("entity-a",g,"a",state) for g in ("one","two")),
                             expected_digest=core.digest())
            r=np.random.default_rng(width)
            cue=r.normal(size=(3,64));other=r.normal(size=(2,64))
            l=Ledger(core,width=width)
            l.observe((ObservedMention(p1.receipt,0,cue),),expected_digest=l.digest(),
                      expected_generation=core.digest())
            self.assertEqual(l.resolve(cue).status,"insufficient_evidence")
            l.observe((ObservedMention(p2.receipt,0,cue),),expected_digest=l.digest(),
                      expected_generation=core.digest())
            self.assertEqual(l.resolve(cue).identity,"a")
            self.assertEqual(l.resolve(cue),l.resolve(cue,flat=True))
            self.assertEqual(Ledger.restore(core,l.snapshot(),expected_digest=l.digest()).resolve(cue),l.resolve(cue))
            trusted=l.digest();doc=decode(l.snapshot(),4<<20)
            self.assertEqual(l.resolve(other).status,"unknown")
            for row in doc["payload"]["rows"]:
                row[3]=fingerprint(other);row[4]=code(other,width,l.seed).hex()
            doc["sha256"]=sha256(encode(doc["payload"])).hexdigest()
            with self.assertRaisesRegex(ValueError,"trusted mention archive digest mismatch"):
                Ledger.restore(core,encode(doc),expected_digest=trusted)
            with self.assertRaises(TypeError):Ledger.restore(core,l.snapshot())
            old=l.snapshot()
            with self.assertRaises(ValueError):
                l.observe((ObservedMention(p1.receipt,0,other),),expected_digest=l.digest(),
                          expected_generation=core.digest())
            self.assertEqual(l.snapshot(),old)
            # Same observed words can refer to another identity; no guess
            # even if first identity has more independent support.
            q,=core.revise((report("entity-b","third","b",state),),expected_digest=core.digest())
            l.observe((ObservedMention(q.receipt,0,cue),),expected_digest=l.digest(),
                      expected_generation=core.digest())
            self.assertEqual(l.resolve(cue).status,"conflict")
            core.revise(revocations=(q.receipt,),expected_digest=core.digest())
            self.assertEqual(l.resolve(cue).identity,"a")
            core.revise(revocations=(p1.receipt,),expected_digest=core.digest())
            self.assertEqual(l.resolve(cue).status,"insufficient_evidence")
            self.assertEqual(Ledger.restore(core,l.snapshot(),expected_digest=l.digest()).resolve(cue).status,"insufficient_evidence")
            doc=decode(l.snapshot(),4<<20);doc["payload"]["rows"][0][2]="b"
            doc["sha256"]=sha256(encode(doc["payload"])).hexdigest()
            forged=encode(doc)
            with self.assertRaises(ValueError):Ledger.restore(core,forged,expected_digest=l.digest())
            with self.assertRaises(ValueError):Ledger.restore(core,forged,expected_digest=sha256(forged).hexdigest())

if __name__=="__main__":
    unittest.main()
