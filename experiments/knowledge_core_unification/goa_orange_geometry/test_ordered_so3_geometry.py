import hashlib,importlib.util,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .ordered_so3_geometry import exp_rotvec,log_rotation,apply_rotvec,minimal_rotvec,proper_kabsch,local_observed_transfer,unit
from .ordered_so3_forecast import FORECAST_MODES,fit_forecast,prefix_logs
from .benchmark_ordered_so3 import controlled,load_hapt_acc,BEFORE

HAS_SCIPY=importlib.util.find_spec('scipy') is not None


class OrderedGeometryTests(unittest.TestCase):
    def test_exp_log_norm_and_cut_guard(self):
        u=np.array([.3,-.4,.7]);R=exp_rotvec(u);np.testing.assert_allclose(R.T@R,np.eye(3),atol=2e-15,rtol=0);self.assertAlmostEqual(np.linalg.det(R),1.);np.testing.assert_allclose(log_rotation(R),u,atol=2e-15,rtol=0)
        x=np.array([.2,.9,-.6]);np.testing.assert_allclose(apply_rotvec(u,x),R@x,atol=2e-15,rtol=0);np.testing.assert_allclose(apply_rotvec(-u,R@x),x,atol=2e-15,rtol=0)
        with self.assertRaises(ValueError):log_rotation(exp_rotvec(np.array([np.pi,0.,0.])))
        with self.assertRaises(ValueError):minimal_rotvec([1.,0.,0.],[-1.,0.,0.])
        with self.assertRaises(ValueError):log_rotation(np.diag([-1.,1.,1.]))
        z=unit(np.array([.6,.7,.1]));u=minimal_rotvec([1.,0.,0.],z);np.testing.assert_allclose(exp_rotvec(u)@np.array([1.,0.,0.]),z,atol=2e-15,rtol=0)

    def test_noncommutation_and_strong_direct_control(self):
        d=controlled();self.assertGreater(d['noncommutator'],.1);self.assertLess(d['ordered_probe_rmse'],1e-12);self.assertLess(d['direct_procrustes_probe_rmse'],1e-12);self.assertLess(d['direct_linear_probe_rmse'],1e-12);self.assertGreater(d['reverse_probe_rmse'],.1);self.assertGreater(d['abelian_probe_rmse'],.1)

    def test_local_target_holdout_and_rank_guard(self):
        rng=np.random.default_rng(42);a=rng.normal(size=(80,3));r1=exp_rotvec(np.array([.6,0.,0.]));r2=exp_rotvec(np.array([0.,.9,0.]));b=a@r1.T;c=b@r2.T;xyz=np.stack([a,b,c]);p=local_observed_transfer(xyz);self.assertTrue(p['qualified']);self.assertLess(p['rows']['0.0']['rows']['ordered_rotation']['relative_mse'],1e-20)
        q=xyz.copy();q[2,1::2]+=1.;z=local_observed_transfer(q);self.assertTrue(z['qualified']);self.assertEqual(z['rows']['0.0']['rotor_angles'],p['rows']['0.0']['rotor_angles']);self.assertEqual(z['rows']['0.0']['noncommutator_frobenius'],p['rows']['0.0']['noncommutator_frobenius']);self.assertGreater(z['rows']['0.0']['rows']['ordered_rotation']['relative_mse'],.1)
        self.assertFalse(local_observed_transfer(np.ones((3,80,3)))['qualified']);line=np.c_[np.linspace(0,5,80),np.zeros((80,2))];self.assertFalse(local_observed_transfer(np.stack([line,line,line]))['qualified'])
        refl=a.copy();refl[:,0]*=-1;R,s,sign=proper_kabsch(a,refl);self.assertAlmostEqual(np.linalg.det(R),1.);self.assertEqual(sign,-1.)

    def test_hapt_accel_only_prefix_target_separation(self):
        # Synthetic source fixture has only accelerometer files, no gyro files.
        labels=[];data=[];starts=[]
        for k,prev in BEFORE.items():
            begin=len(data)+1;data.extend([[1.,0.,0.]]*80);labels.append([1,1,prev,begin,len(data)]);start=len(data)+1;data.extend([[1.,.1,0.]]*8+[[1.,.2,0.]]*8+[[1.,.3,0.]]*24);labels.append([1,1,k,start,len(data)]);starts.append(len(data));data.extend([[0.,1.,0.]]*64)
        def make(path,arr):
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('RawData/labels.txt','\n'.join(' '.join(map(str,x)) for x in labels));z.writestr('RawData/acc_exp01_user01.txt','\n'.join(' '.join(map(str,x)) for x in arr))
            return hashlib.sha256(path.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.zip';h=make(p,data)
            with patch('experiments.knowledge_core_unification.goa_orange_geometry.benchmark_ordered_so3.HAPT_SHA',h):r,u,_=load_hapt_acc(p)
            self.assertEqual(len(r),6);self.assertEqual(u,[1]);b=np.asarray(data).copy();b[starts[0]:starts[0]+64]=[0.,0.,1.];h=make(p,b)
            with patch('experiments.knowledge_core_unification.goa_orange_geometry.benchmark_ordered_so3.HAPT_SHA',h):q,_,_=load_hapt_acc(p)
            np.testing.assert_array_equal(r[0].v,q[0].v);np.testing.assert_array_equal(r[0].logs,q[0].logs);self.assertFalse(np.array_equal(r[0].target,q[0].target))

    def test_prefix_E_models_equal_budget_and_deterministic(self):
        rng=np.random.default_rng(8);v=unit(rng.normal(size=(24,3,3)));u=np.stack([prefix_logs(x) for x in v]);y=unit(rng.normal(size=(24,3)))
        for m in FORECAST_MODES:
            if m.endswith('lie'):continue
            a,_=fit_forecast(v,u,y,m,.1,'a'*64);b,_=fit_forecast(v,u,y,m,.1,'a'*64);self.assertEqual(a.digest,b.digest);self.assertEqual(a.reserved_numeric_bytes,256);p,fb=a.predict(v,u);np.testing.assert_allclose(np.linalg.norm(p,axis=1),1.,atol=1e-12,rtol=0)
            with self.assertRaises(ValueError):a.state.flags.writeable=True

    @unittest.skipUnless(HAS_SCIPY,'detached Lie nonlinear fit needs scipy')
    def test_prefix_Lie_models_same_capacity_and_norm(self):
        rng=np.random.default_rng(10);v=unit(rng.normal(size=(24,3,3)));u=np.stack([prefix_logs(x) for x in v]);y=unit(rng.normal(size=(24,3)))
        for m in ('ordered_lie','abelian_lie'):
            a,s=fit_forecast(v,u,y,m,1.,'b'*64);self.assertEqual(a.active_numeric_bytes,24*8);self.assertEqual(a.reserved_numeric_bytes,256);self.assertGreater(s['actual_residual_calls'],0);p,fb=a.predict(v,u);self.assertEqual(fb,0);np.testing.assert_allclose(np.linalg.norm(p,axis=1),1.,atol=1e-12,rtol=0)
            if m=='ordered_lie':r,_=a.predict(v,u,reverse=True);self.assertGreater(np.linalg.norm(p-r),.001)

if __name__=='__main__':unittest.main()
