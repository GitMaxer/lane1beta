"""Wave60 pure contracts: physical schedule and scoped admission, not quality."""
import unittest
from types import SimpleNamespace
from ziwago.scco.replay_pacing import released_mass,event_mass_order
from ziwago.scco.fresh_replay import FreshReplay
from ziwago.scco.episodic_replay import PERSISTENT_MODE
from ziwago.organism.episodic_residual import ResidualBank,ARMS
from ziwago.organism.recall_probe import recall_probe,current_probe
from tools.probes.residual_replay import replay_summary


class Wave60Contracts(unittest.TestCase):
    def test_release_is_monotone_and_carry_forward_only(self):
        quota=[released_mass(.2,i,6) for i in range(1,7)]
        self.assertEqual(quota[-1],.2)
        self.assertAlmostEqual(quota[0],.2/6)
        self.assertTrue(all(b>a for a,b in zip(quota,quota[1:])))
        for args in ((.2,0,6),(.2,7,6),(.2,True,6),(float("nan"),1,6)):
            with self.assertRaises(ValueError): released_mass(*args)
        core=SimpleNamespace(chemistry=SimpleNamespace(is_awake=True,tick=5))
        scope=FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},wave58=True,mass_cap=.2,pace_cycles=6,pace_cycle_ticks=8)
        self.assertEqual(scope.released_cap,0.)
        first=scope.begin_cycle(1)
        self.assertAlmostEqual(first["released_cap"],.2/6)
        scope.applied_mass=.02
        with self.assertRaises(RuntimeError): scope.begin_cycle(3)
        with self.assertRaises(RuntimeError): scope.begin_cycle(2)
        core.chemistry.tick=13
        second=scope.begin_cycle(2)
        self.assertAlmostEqual(second["carried_allowance"],.2/6-.02)
        core.chemistry.is_awake=False
        with self.assertRaises(RuntimeError): scope.begin_cycle(3)
        with self.assertRaises(ValueError):
            FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},wave58=True,pace_cycles=6)
        with self.assertRaises(ValueError):
            FreshReplay(core,PERSISTENT_MODE,{},"wave57",{},wave58=True,mass_cap=.2,event_mass_fair=True)

    def test_mass_debt_ranks_only_eligible_fresh_distinct_slots(self):
        def row(cohort,lane,status,event):
            return {"cohort":cohort,"lane":lane,"status":status,"event_id":event}
        rows=[row("fresh","distinct","positive","a"),row("carried",None,"positive",None),
              row("fresh","distinct","no_tag","c"),row("fresh","shared","positive","d"),
              row("fresh","distinct","positive","b"),row("fresh","distinct","positive","c")]
        order=list(range(6))
        self.assertEqual(event_mass_order(order,rows,{"a":.04,"b":.01}),[5,1,2,3,4,0])
        self.assertEqual(event_mass_order(order,rows,{}),order)
        with self.assertRaises(ValueError): event_mass_order(order,rows,{"a":-1.})
        with self.assertRaises(ValueError): event_mass_order([0,0,2,3,4,5],rows,{})

    def test_residual_scope_requires_sealed_owning_bank(self):
        a=SimpleNamespace(_evaluation_depth=1,learning_enabled=False,life=SimpleNamespace(learning_enabled=False))
        b=SimpleNamespace(_evaluation_depth=1,learning_enabled=False,life=SimpleNamespace(learning_enabled=False))
        bank=ResidualBank(a)
        for arm in ARMS:
            with self.assertRaises(ValueError):
                with recall_probe(a,arm,10): pass
            with self.assertRaises(ValueError):
                with recall_probe(a,arm,10,residual_bank=bank): pass
        # This test checks ownership admission, not vector hashing.
        bank._sealed=True
        with self.assertRaises(ValueError):
            with recall_probe(b,ARMS[0],10,residual_bank=bank): pass
        with self.assertRaises(ValueError):
            with recall_probe(a,"baseline",10,residual_bank=bank): pass
        with recall_probe(a,ARMS[0],10,residual_bank=bank) as p:
            self.assertIs(current_probe(a),p)
            self.assertIsNone(current_probe(b))
        self.assertIsNone(current_probe(a))

    def test_unreached_cap_does_not_count_as_matched(self):
        def branch(m):
            captures=[] if not m else [{"transfer":{"applied_transfer_l1":m},
               "positive":True,"selected":"fresh","specificity":{"lane":"distinct","event_id":"a"}}]
            return {"applied_transfer_l1":m,"cycles":[{"native_captures":captures}]}
        result=replay_summary({"awake_hold":branch(0.),"frontloaded_persistent":branch(.2),
            "paced_persistent":branch(.19),"paced_mass_fair":branch(.19)})
        self.assertFalse(any(x["matched"] for x in result["mass_comparisons"].values()))
        self.assertEqual(result["by_branch"]["paced_persistent"]["distinct_mass_by_event"],{"a":.19})
