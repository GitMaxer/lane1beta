import os
from pathlib import Path
import unittest

import numpy as np
import torch

from per_anchor_gain import exact_alias_certificate, solve_lp, analyze, FRACTIONS

class PerAnchorGainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_alias_bound_at_all_fractions(self):
        b=[2.,1.]
        C=[[1.,3.],[2.,1.],[0.,0.]]
        for f in FRACTIONS:
            cert=exact_alias_certificate(b,C,f)
            self.assertEqual(cert["alias_indices"],[1])
            self.assertTrue(cert["uniform_exact_feasible"])
            self.assertAlmostEqual(cert["exact_bound_float"],3.*f)
            self.assertAlmostEqual(solve_lp(b,C,f)["primal"],f,places=8)

    def test_without_alias_solver_can_improve(self):
        # General numerical solver must not accidentally hardcode uniform.
        b=[2.,1.]
        C=[[1.,0.],[0.,0.]]
        self.assertIsNone(exact_alias_certificate(b,C,.25))
        r=solve_lp(b,C,.25)
        self.assertAlmostEqual(r["primal"],.5)
        self.assertAlmostEqual(r["dual_bound"],.5)
        self.assertEqual(r["g"],[.25,1.])

    def test_zero_budget_free_vs_overlap(self):
        free=solve_lp([2.,1.],[[1.,0.]],0.)
        self.assertEqual(free["g"],[0.,1.])
        self.assertAlmostEqual(free["primal"],1./3.)
        blocked=solve_lp([2.,1.],[[2.,1.]],0.)
        self.assertEqual(blocked["g"],[0.,0.])
        self.assertEqual(blocked["primal"],0.)

    def test_invalid_budget_and_coefficients_refused(self):
        # Negative budget makes the nonnegative problem infeasible; reject
        # rather than returning an arbitrary optimum or epsilon relaxation.
        for b,C,f in [([1.],[[1.]],-.01),([1.],[[1.]],1.01),
                      ([1.],[[-1.]],.1),([float("nan")],[[1.]],.2),
                      ([0.],[[0.]],.5),([1.,2.],[[1.]],.2)]:
            with self.assertRaises(ValueError):
                solve_lp(b,C,f)

    def test_exact_archive_and_actual_coefficients(self):
        path=os.environ.get("PER_ANCHOR_RAW_RECEIPT")
        if not path:
            self.skipTest("set PER_ANCHOR_RAW_RECEIPT to archived v5 JSONL")
        raw=Path(path).read_bytes()
        with self.assertRaises(AssertionError):
            analyze(raw+b"\n")
        rows=analyze(raw)
        writers=[x for x in rows if x["kind"]=="writer"]
        budgets=[x for x in rows if x["kind"]=="budget"]
        self.assertEqual(len(writers),2)
        self.assertEqual(len(budgets),14)
        self.assertEqual([x["aliases"][0]["old_id"] for x in writers],["A1","A2"])
        self.assertTrue(all(x["stock_rows_exact"] and x["zero_rows_exact"] for x in writers))
        self.assertTrue(all(x["aliases"][0]["actual_archived_fixed_basal_read_pairs_identical"]==14
                            for x in writers))
        for x in budgets:
            self.assertAlmostEqual(x["numerical_lp"]["primal"],x["fraction"],places=8)
            self.assertTrue(x["compact_global_projected_costs_match"])
            if 0.<x["fraction"]<1.:
                self.assertEqual(len(x["aggregate_violating_anchor_ids"]),1)

if __name__=="__main__":
    unittest.main()
