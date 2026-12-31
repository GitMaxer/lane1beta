import unittest
from .test_scope_operator import Fixture
from .scope_operator import fit
from .predicate_span import SpanGrammar,SpanWitness,verify_intervals
from .predicate_grounding import Owner,fingerprint
from .test_predicate_grounding import packet

class PredicateSpanTests(unittest.TestCase):
    def test_no_repeat_and_multitoken_roles_with_current_predicate(self):
        f=Fixture();tr,_=f.batch("fit");ca,_=f.batch("cal")
        m=SpanGrammar.learn(fit(tr,ca,mode="slots"),tr)
        a,b,c,d=[(f.rare(),f.rare()) for _ in range(4)]
        u,v=(f.rare(),),(f.rare(),)
        # Passive event-negation in first clause; active affirmative second.
        views=(*a,f.was,f.not_,*u,f.by,*b,f.sep,*c,*v,*d,f.end)
        owner=Owner(("u","v"))
        self.assertNotEqual(m.parse(owner,views).status,"candidate")
        for identity,cue in (("u",u),("v",v)):
            for g in ("r","b"):owner.write(packet(identity,g,True),cue)
        q=m.parse(owner,views)
        self.assertEqual(q.status,"candidate")
        self.assertEqual(q,m.parse(owner,views,flat=True))
        self.assertEqual(q.clauses[0].orientation,3)
        self.assertEqual(q.clauses[0].role_spans,((6,8),(0,2)))
        self.assertEqual(q.clauses[1].role_spans,((9,11),(12,14)))
        witnesses=tuple(tuple(SpanWitness(span,fingerprint(views[span[0]:span[1]]))
                             for span in clause.role_spans) for clause in q.clauses)
        self.assertTrue(verify_intervals(q,views,witnesses))
        # Prefix/outside filler isn't a verified participant identity.
        extended=(f.rare(),*views)
        candidate=m.parse(owner,extended)
        self.assertEqual(candidate.status,"candidate")
        self.assertFalse(verify_intervals(candidate,extended,witnesses))
        # Known additional predicate in a participant span blocks the parse.
        extra=(*views[:8],*v,*views[8:])
        self.assertNotEqual(m.parse(owner,extra).status,"candidate")
        owner.revoke(owner.entries["u"].pins[0])
        self.assertEqual(m.parse(owner,views).status,"predicate_unqualified")

if __name__=="__main__":
    unittest.main()
