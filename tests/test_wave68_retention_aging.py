"""Pure isolation and budget contracts, not native performance evidence."""
import unittest
from types import SimpleNamespace as NS
from ziwago.organism.retention_aging import aging_scope, current_aging_scope, before_aging


def owner(cells=8):
    syn=NS(w_fast=NS(numel=lambda:cells))
    return NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        chemistry=NS(tick=10,is_awake=True),moe_cortex=NS(columns=[NS(w_ff=syn,pyr=NS(cfg=NS(dt=1.)))]))


class AgingContracts(unittest.TestCase):
    def test_inactive_hook_is_noop(self):
        for flag in (None,False,True):
            self.assertEqual(before_aging(object(),clock_tick=None,dt_ms=100.,
                decay_weights=flag,plasticity_enabled=None,pre_active=None),(None,flag))

    def test_scope_rejects_non_durable_or_training(self):
        for flag in ("learning_enabled","_evaluation_depth"):
            core=owner()
            setattr(core,flag,False if flag=="learning_enabled" else 1)
            with self.assertRaises(RuntimeError):
                with aging_scope(core,"autonomous_ff",ticks=1):pass
        core=owner()
        core.life.training_active=True
        with self.assertRaises(RuntimeError):
            with aging_scope(core,"stock",ticks=1):pass

    def test_reject_invalid_budget_and_alias(self):
        core=owner(9)
        for kwargs in ({"ticks":0},{"ticks":4097},{"ticks":1,"max_cells":8}):
            with self.assertRaises(RuntimeError):
                with aging_scope(core,"stock",**kwargs):pass
        core.moe_cortex.columns*=2
        with self.assertRaises(RuntimeError):
            with aging_scope(core,"stock",ticks=1):pass

    def test_missing_native_clock_resets_scope_and_unknown_synapse_untouched(self):
        core=owner()
        with self.assertRaisesRegex(RuntimeError,"missed"):
            with aging_scope(core,"stock",ticks=1) as scope:
                self.assertIs(current_aging_scope(),scope)
                self.assertEqual(before_aging(object(),clock_tick=11,dt_ms=1.,
                    decay_weights=False,plasticity_enabled=False,pre_active=False),(None,False))
                with self.assertRaises(RuntimeError):
                    with aging_scope(core,"stock",ticks=1):pass
        self.assertIsNone(current_aging_scope())

    def test_exception_never_leaks_scope(self):
        with self.assertRaisesRegex(ValueError,"abort"):
            with aging_scope(owner(),"stock",ticks=1):raise ValueError("abort")
        self.assertIsNone(current_aging_scope())
