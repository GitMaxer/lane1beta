"""CPU references only; no native memory changes or corpus access."""
from hashlib import sha256
import unittest

import numpy as np

from tools.probes.cam_research.cam_compression import (
    OfflineSplit, TrainingExample, archive_exact_events, evaluate_compression,
    evaluate_reserve, fit_compression, select_rank, select_training_curriculum,
    select_sll_delta_rank, materialize_selected_sll, evaluate_sll_reserve,
)


def _dataset(name, n=256, seed=5, nuisance=10., *, protected=False):
    rng = np.random.default_rng(seed)
    y = np.tile([-1., 1.], n // 2)
    rng.shuffle(y)
    x = np.column_stack([rng.normal(0, nuisance, n), .3*y+rng.normal(0,.15,n)])
    mask = y == 1 if protected else None
    return OfflineSplit(name, x, y[:, None], [f"{name}-{i//4}" for i in range(n)],
                        mask, "classification")


class CompressionTest(unittest.TestCase):
    def test_predictive_preserves_low_variance_relevant_signal(self):
        train = _dataset("train", seed=20261227, n=4096)
        dev = _dataset("dev", seed=20261228, n=4096, nuisance=20.)
        pred = fit_compression(train, 1, method="predictive")
        pca = fit_compression(train, 1, method="pca")
        random = fit_compression(train, 1, method="random", seed=17)
        full = fit_compression(train, 2, method="full")
        p = evaluate_compression(pred, dev)
        a = evaluate_compression(pca, dev)
        b = evaluate_compression(random, dev)
        self.assertGreater(p.task_accuracy, .95)
        self.assertLess(a.task_accuracy, .55)
        self.assertLess(b.task_accuracy, .65)
        self.assertGreater(p.reconstruction_mse, a.reconstruction_mse * 100)
        self.assertEqual(p.latent_feature_bytes, p.raw_feature_bytes // 2)
        np.testing.assert_allclose(full.reconstruct(dev.features), dev.features, atol=1e-12)
        self.assertLess(evaluate_compression(full, dev).reconstruction_mse, 1e-20)
        np.testing.assert_array_equal(random.basis, fit_compression(train,1,method="random",seed=17).basis)
        self.assertLess(abs(float(pred.basis[0, 0])), .01)

    def test_protected_span_requires_rank_and_exact_reconstruction_of_train_rows(self):
        # Centered train-protected rows span first and second axes, independently
        # of third-axis predictive features. Rank 1 cannot preserve both.
        x = np.array([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,2.],[0.,0.,-2.]])
        y = x[:, 2:3]
        mask = np.array([True, True, True, True, False, False])
        train = OfflineSplit("train", x, y, [f"t{i}" for i in range(6)], mask)
        with self.assertRaisesRegex(ValueError, "Rank insufficient"):
            fit_compression(train, 1, protect_train=True)
        model = fit_compression(train, 2, protect_train=True)
        self.assertEqual(model.protected_span_rank, 2)
        np.testing.assert_allclose(model.reconstruct(x[mask]), x[mask], atol=1e-10)
        self.assertTrue(np.allclose(model.basis.T @ model.basis, np.eye(2)))
        self.assertFalse(model.basis.flags.writeable)
        with self.assertRaises(ValueError):
            model.basis.setflags(write=True)
        dev = OfflineSplit("dev", x, y, [f"d{i}" for i in range(6)], mask)
        sel = select_rank(train, dev, (1, 2, 3), max_task_mse=1e-4,
                          max_protected_projection_mse=1e-12, protect_train=True)
        self.assertEqual(sel.selected.rank, 3)
        self.assertEqual(sel.trials[0].reason,"rank_below_protected_span")
        self.assertFalse(sel.trials[1].admissible)
        self.assertTrue(sel.trials[2].admissible)

    def test_rank_selection_is_dev_only_and_reserve_pure_eval(self):
        train = _dataset("train", seed=4, protected=True)
        dev = _dataset("dev", seed=7, protected=True)
        reserve = _dataset("reserve", seed=8, protected=True)
        with self.assertRaisesRegex(ValueError, "train-only"):
            fit_compression(dev, 1)
        with self.assertRaisesRegex(ValueError, "train and dev"):
            select_rank(train, reserve, (1,2), max_task_mse=.5)
        selected = select_rank(train, dev, (2,1), max_task_mse=.4, min_accuracy=.9,
                               min_protected_accuracy=.9)
        self.assertIsNotNone(selected.selected)
        self.assertEqual(selected.selected.rank, 1)
        copy = selected.selected.basis.copy()
        report = evaluate_reserve(selected, reserve)
        self.assertEqual(report.split, "reserve")
        self.assertGreater(report.task_accuracy, .9)
        np.testing.assert_array_equal(copy, selected.selected.basis)
        with self.assertRaisesRegex(ValueError, "reserve is separate"):
            evaluate_compression(selected.selected, reserve)
        with self.assertRaisesRegex(ValueError,"requires an admissible"):
            evaluate_reserve(select_rank(train,dev,(1,2),max_task_mse=0.),reserve)

    def test_reject_family_overlap_train_dev_or_dev_reserve(self):
        train = _dataset("train")
        dev = _dataset("dev")
        leak = OfflineSplit("dev", dev.features, dev.targets, train.families, outcome="classification")
        with self.assertRaisesRegex(ValueError,"family overlap"):
            select_rank(train, leak, (1,), max_task_mse=1.)
        selection = select_rank(train, dev, (1,), max_task_mse=1.)
        leak = OfflineSplit("reserve", dev.features, dev.targets, dev.families, outcome="classification")
        with self.assertRaisesRegex(ValueError,"family overlap"):
            evaluate_reserve(selection, leak)

    def test_missing_protected_is_not_success(self):
        train = _dataset("train")
        dev = _dataset("dev")
        model = fit_compression(train,1)
        report = evaluate_compression(model, dev)
        self.assertEqual(report.protected_rows,0)
        self.assertIsNone(report.protected_task_mse)
        self.assertIsNone(report.protected_projection_mse)
        self.assertIsNone(report.protected_accuracy)
        with self.assertRaisesRegex(ValueError, "protected threshold"):
            select_rank(train, dev, (1,), max_task_mse=1., max_protected_task_mse=.5)
        with self.assertRaisesRegex(ValueError, "without attested"):
            fit_compression(train,1,protect_train=True)

    def test_reject_nan_complex_bad_matrix_or_mask(self):
        x = np.zeros((3,2));y = np.zeros((3,1)); f = ['a','b','c']
        for bad in (x+float('nan'), x.astype(complex), x.astype(bool), x[:,0], np.zeros((0,2))):
            with self.assertRaises(ValueError):
                OfflineSplit('train', bad, y, f)
        with self.assertRaises(ValueError):
            OfflineSplit("train",x,y,f,np.array([0,1,0]))
        with self.assertRaises(ValueError):
            OfflineSplit("train",x,y,f,outcome="classification")
        train=OfflineSplit("train",x,y,f)
        for rank in (0,-1,3,True,1.9):
            with self.assertRaises(ValueError):
                fit_compression(train,rank)
        for ridge in (0.,float('nan'),-1.,True):
            with self.assertRaises(ValueError):
                fit_compression(train,1,ridge=ridge)

    def test_family_macro_metric_prevents_repeated_easy_rows_dominating(self):
        # The train-only predictor gives +1 for x=1 and -1 for x=-1.
        tr=OfflineSplit('train',np.array([[1.],[-1.],[1.],[-1.]]),
                        np.array([[1.],[-1.],[1.],[-1.]]),['a','b','a','b'],outcome='classification')
        dev=OfflineSplit('dev',np.ones((10,1)),np.array([[1.]]*9+[[-1.]]),
                         ['easy']*9+['hard'],outcome='classification')
        model=fit_compression(tr,1)
        report=evaluate_compression(model,dev)
        self.assertAlmostEqual(report.task_accuracy,.9)
        self.assertAlmostEqual(report.family_accuracy,.5)
        self.assertGreater(report.family_task_mse,report.task_mse)
        micro=select_rank(tr,dev,[1],max_task_mse=5.,min_accuracy=.9)
        macro=select_rank(tr,dev,[1],max_task_mse=5.,min_accuracy=.9,min_family_accuracy=.9)
        self.assertIsNotNone(micro.selected)
        self.assertIsNone(macro.selected)
        self.assertIn('family_accuracy',macro.trials[0].reason)

    def test_constant_data_rank_deficient_and_multiclass(self):
        x=np.ones((4,3)); y=np.eye(2)[[0,1,0,1]]
        train=OfflineSplit("train",x,y,['a','b','c','d'],outcome='classification')
        dev=OfflineSplit("dev",x,y,['e','f','g','h'],outcome='classification')
        m=fit_compression(train,3)
        report=evaluate_compression(m,dev)
        self.assertEqual(report.reconstruction_mse,0.)
        self.assertEqual(report.task_accuracy,.5)
        self.assertEqual(m.basis.shape,(3,3))
        self.assertTrue(np.allclose(m.basis.T@m.basis,np.eye(3)))

    def test_immutable_input_observations(self):
        x=np.arange(8,dtype=float).reshape(4,2); y=np.zeros((4,1));
        a=OfflineSplit('train',x,y,['a','b','c','d'])
        x[:]=99.; y[:]=99.
        self.assertFalse(np.any(a.features==99))
        self.assertFalse(np.any(a.targets==99))
        with self.assertRaises(ValueError):a.features[0,0]=77

    def test_overflow_fails_closed(self):
        x=np.array([[1e308,1.],[1e308,2.]])
        train=OfflineSplit("train",x,np.zeros((2,1)),["a","b"])
        with self.assertRaisesRegex(ValueError,"overflow"):
            fit_compression(train,1)


class CurriculumArchiveTest(unittest.TestCase):
    def test_curriculum_real_selector_minimum_coverage_and_cost(self):
        a=TrainingExample("train","a","fam1",("common",),(1.,0.),1.,utility=.7)
        b=TrainingExample("train","b","fam1",("common",),(1.,0.),.5,utility=.1)
        c=TrainingExample("train","c","fam2",("rare",),(0.,1.),1.5,utility=.9)
        picked, receipt=select_training_curriculum([b,a,c], budget=2.5,max_per_family=1,
                             min_coverage={"rare":1},dev_families=["dev1"],reserve_families=["r1"])
        self.assertIn(c,picked)
        self.assertLessEqual(receipt['cost'],2.5)
        self.assertEqual(receipt['coverage']['rare'],1)
        self.assertEqual(receipt['families']['fam1'],1)

    def test_curriculum_conflict_penalty_and_provenance(self):
        a=TrainingExample("train","a","fam1",(),(1.,),1.,utility=.8,conflict=.9)
        b=TrainingExample("train","b","fam2",(),(1.,),1.,utility=.8,conflict=0.)
        chosen,_=select_training_curriculum([a,b],budget=1.,max_per_family=1,alpha=0.)
        self.assertEqual(chosen,(b,))
        with self.assertRaisesRegex(ValueError,"family overlap"):
            select_training_curriculum([a,b],budget=1.,max_per_family=1,reserve_families=['fam2'])
        with self.assertRaisesRegex(ValueError,"train-only"):
            select_training_curriculum([TrainingExample('reserve','c','fam3',(),(0.,),1.)],
                                       budget=1.,max_per_family=1)

    def test_lossless_archive_reports_observation_mask_and_actual_bytes(self):
        events=np.zeros((12,2,1,128),dtype=bool)
        seen=np.ones((12,2),dtype=bool)
        events[0,0,0,4]=True
        events[1]=events[0]
        seen[2,0]=False
        anchor=sha256(b'isolated CAM test').digest()
        blob,receipt=archive_exact_events(events,seen,start_tick=50,source_anchor=anchor)
        self.assertTrue(receipt['exact_roundtrip'])
        self.assertEqual(receipt['end_tick'],61)
        self.assertEqual(receipt['raw_boolean_bytes'],events.nbytes+seen.nbytes)
        self.assertEqual(receipt['archive_bytes'],len(blob))
        self.assertAlmostEqual(receipt['ratio'],(events.nbytes+seen.nbytes)/len(blob))
        self.assertGreater(receipt['ratio'],1.)
        with self.assertRaises(ValueError):
            archive_exact_events(events.astype(float),seen,start_tick=50,source_anchor=anchor)
        events[2,0,0,0]=True
        with self.assertRaises(ValueError):
            archive_exact_events(events,seen,start_tick=50,source_anchor=anchor)


class SLLRankTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch optional for NumPy-only compression")
        self.torch = torch
        self.base = torch.tensor([[1.,-1.,0.],[0.,0.,1.]])
        self.a = torch.tensor([[-2.,0.],[0.,.2]])
        self.b = torch.tensor([[1.,-1.,0.],[0.,0.,1.]])
        self.features = torch.tensor([[1.,0.],[1.,0.],[-1.,0.],[-1.,0.]])
        self.columns = torch.tensor([1,1,0,0])
        self.mask = torch.tensor([True,False,True,False])
        self.source = sha256(b"isolated native-coordinate reference").hexdigest()

    def _select(self, **kw):
        cfg=dict(source_anchor=self.source,train_families=['old'],dev_families=['a','a','b','b'],
                 ranks=[0,1,2],max_nll=.5,min_accuracy=.9,protected_dev_mask=self.mask,chunk=2)
        cfg.update(kw)
        return select_sll_delta_rank(self.base,self.a,self.b,self.features,self.columns,**cfg)

    def test_select_minimum_rank_by_exact_full_vocab(self):
        from ziwago.cognition.language.sll_bulk_objective import score_full_vocab
        original=self.base.clone(); a0=self.a.clone(); b0=self.b.clone()
        selected=self._select()
        self.assertEqual(selected.selected_rank,1)
        self.assertEqual(selected.baseline.correct,0)
        self.assertEqual(selected.trials[1].correct,4)
        self.assertEqual(selected.trials[1].protected_correct,2)
        weight=materialize_selected_sll(self.base,selected,source_anchor=self.source,chunk=2)
        actual=score_full_vocab(self.features,weight,self.columns,2)
        self.assertAlmostEqual(actual['mean_nll'],selected.trials[1].mean_nll)
        self.assertTrue(self.torch.equal(original,self.base))
        self.assertTrue(self.torch.equal(a0,self.a))
        self.assertTrue(self.torch.equal(b0,self.b))
        reserve=evaluate_sll_reserve(self.base,selected,self.features,self.columns,
                                    source_anchor=self.source,reserve_families=['c','c','d','d'])
        self.assertEqual(reserve.correct,4)
        self.assertEqual(reserve.reason,"reserve_measurement_only")

    def test_source_and_factor_identity_and_split_guards(self):
        chosen=self._select()
        with self.assertRaisesRegex(ValueError,"changed source"):
            materialize_selected_sll(self.base+1,chosen,source_anchor=self.source)
        with self.assertRaisesRegex(ValueError,"changed source"):
            materialize_selected_sll(self.base,chosen,source_anchor='0'*64)
        with self.assertRaisesRegex(ValueError,"family overlap"):
            self._select(dev_families=['old','a','b','b'])
        with self.assertRaisesRegex(ValueError,"family overlap"):
            evaluate_sll_reserve(self.base,chosen,self.features,self.columns,
                                 source_anchor=self.source,reserve_families=['c','a','d','d'])
        chosen.a[0,0]+=1
        with self.assertRaisesRegex(ValueError,"changed source"):
            materialize_selected_sll(self.base,chosen,source_anchor=self.source)

    def test_explicit_abstention_and_zero_rank_baseline(self):
        no=self._select(max_nll=0.)
        self.assertIsNone(no.selected_rank)
        with self.assertRaisesRegex(ValueError,"No admissible rank"):
            materialize_selected_sll(self.base,no,source_anchor=self.source)
        zero=self._select(max_nll=10.,min_accuracy=0.)
        self.assertEqual(zero.selected_rank,0)
        self.assertTrue(self.torch.equal(self.base,materialize_selected_sll(self.base,zero,source_anchor=self.source)))
        with self.assertRaisesRegex(ValueError,"Protected dev threshold"):
            self._select(protected_dev_mask=None,max_protected_nll=.5)


if __name__ == '__main__':
    unittest.main()
