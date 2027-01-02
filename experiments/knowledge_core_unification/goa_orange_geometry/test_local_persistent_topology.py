import hashlib,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .local_persistent_topology import persistent_h0_h1,full_boundary_oracle,normalize_cloud,sample_delay,signature,_farthest_indices
from .local_topology_features import MODES,WIDTHS,extract_window,future_recurrence
from .benchmark_local_topology import Window,USECOLS,load_mhealth,_indices_for,_class_arm,_reg_arm


class LocalTopologyTests(unittest.TestCase):
    def test_exact_square_line_triangle_and_duplicate(self):
        sq=np.array([[0,0],[1,0],[1,1],[0,1.]]);p=persistent_h0_h1(sq);np.testing.assert_array_equal(p.h0,[1.,1.,1.]);np.testing.assert_allclose(p.h1,[[1.,np.sqrt(2)]],atol=0,rtol=0);self.assertEqual(p.edges,6);self.assertEqual(p.triangles,4)
        line=np.c_[np.arange(12),np.zeros(12)];self.assertEqual(persistent_h0_h1(line).longest_loop,0.)
        self.assertEqual(persistent_h0_h1(sq[:3]).longest_loop,0.);self.assertEqual(persistent_h0_h1(np.zeros((24,3))).longest_loop,0.)
        with self.assertRaises(ValueError):persistent_h0_h1(np.zeros((33,3)))
        with self.assertRaises(ValueError):persistent_h0_h1(sq*np.nan)

    def test_independent_full_matrix_oracle_with_ties(self):
        r=np.random.default_rng(42)
        for _ in range(60):
            a=r.integers(-2,3,(int(r.integers(2,9)),3)).astype(np.float64);p=persistent_h0_h1(a);h0,h1=full_boundary_oracle(a);np.testing.assert_array_equal(p.h0,h0);np.testing.assert_array_equal(p.h1,h1)

    def test_circle_invariance_and_noise_bound(self):
        t=np.arange(24)*2*np.pi/24;a=np.c_[np.cos(t),np.sin(t)];p=persistent_h0_h1(a);self.assertGreater(p.longest_loop,1.)
        r=np.random.default_rng(9);rot=np.array([[.6,-.8],[.8,.6]]);x,_=normalize_cloud((a@rot*2.7+[3.,1.])[r.permutation(24)]);q=persistent_h0_h1(x);np.testing.assert_allclose(p.h0,q.h0,atol=1e-12,rtol=0);np.testing.assert_allclose(p.h1,q.h1,atol=1e-12,rtol=0)
        x,_=normalize_cloud(a+r.normal(size=a.shape)*.1);q=persistent_h0_h1(x);delta=np.max(np.linalg.norm(a-x,axis=1));self.assertLessEqual(abs(p.longest_loop-q.longest_loop),4*delta)
        s=np.sin(np.arange(250)/50*2*np.pi*1.25);p=persistent_h0_h1(sample_delay(s,10));q=persistent_h0_h1(sample_delay(s[r.permutation(len(s))],10));self.assertGreater(p.longest_loop,q.longest_loop)
        ui=np.rint(np.linspace(0,len(s)-21,24)).astype(int);old,_=normalize_cloud(np.c_[s[ui],s[ui+10],s[ui+20]]);self.assertGreater(p.longest_loop,persistent_h0_h1(old).longest_loop)
        ix=_farthest_indices(np.c_[s,s],24);self.assertEqual(len(set(ix)),24);np.testing.assert_array_equal(ix,_farthest_indices(np.c_[s,s],24))
        self.assertEqual(signature(p,6).shape,(6,));self.assertEqual(signature(p,14).shape,(14,))

    def test_acceleration_only_source_columns(self):
        # Unused fields contain deliberately nonnumeric tokens: parser must
        # materialize only selected acceleration and activity fields.
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'m.zip';fields=['UNUSED']*24
            for i in USECOLS:fields[i]='1.0' if i!=23 else '4'
            line=' '.join(fields)+'\n'
            with zipfile.ZipFile(p,'w') as z:
                for actor in range(1,11):z.writestr(f'MHEALTHDATASET/mHealth_subject{actor}.log',line*250)
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            with patch('experiments.knowledge_core_unification.goa_orange_geometry.benchmark_local_topology.MHEALTH_SHA',h):
                rows,meta=load_mhealth(p,cap=1)
            self.assertEqual(len(rows),10);self.assertEqual(len(meta),10);self.assertEqual(rows[0].acceleration.shape,(250,3,3));self.assertTrue(np.all(rows[0].acceleration==1))
            self.assertFalse(set(USECOLS)&{3,4,8,9,10,11,12,13,17,18,19,20,21,22})

    def test_equal_width_and_future_prefix_separation(self):
        r=np.random.default_rng(7);a=r.normal(size=(250,3,3));b=a.copy();b[125:]=0.
        f,_,_=extract_window(a[:125]);g,_,_=extract_window(b[:125])
        for m in MODES:
            for w in WIDTHS:np.testing.assert_array_equal(f[m][w],g[m][w]);self.assertEqual(f[m][w].shape,(w,))
        self.assertFalse(np.array_equal(future_recurrence(a[125:]),future_recurrence(b[125:])))
        with self.assertRaises(ValueError):future_recurrence(a)

    def test_group_disjoint_and_strict_omitted_regression(self):
        r=np.random.default_rng(8);raw=np.zeros((250,3,3));rows=[Window(a,k,k*250,k*250+250,raw) for a in range(1,11) for k in range(1,13)];groups,idx=_indices_for(rows,11,4)
        for i,g in enumerate(groups):
            for other in groups[:i]:self.assertFalse(set(g)&set(other))
        y=np.array([v.activity for v in rows]);actors=np.array([v.actor for v in rows]);self.assertFalse(np.any(y[idx[0]]==4));self.assertTrue(np.any(y[idx[1]]==4));x=r.normal(size=(len(rows),24));target=r.uniform(size=(len(rows),3));c=_class_arm(x,y,actors,idx,4);a=_reg_arm(x,target,y,actors,idx,4)
        self.assertEqual(c['fit_bank_numeric_bytes'],len(idx[0])*24*8);self.assertEqual(a['held_omitted_count'],3);self.assertEqual(a['reader_numeric_bytes'],(24*2+24*3+3)*8)

if __name__=='__main__':unittest.main()
