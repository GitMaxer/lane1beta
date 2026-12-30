import dataclasses,hashlib,unittest
import numpy as np
from full_utility import Input,choose,_bounded_candidate,_top,_known_extrema,_delta,_margin,_fast_margin

def make(seed=101,n=12,v=257,case='random',known=8):
    rng=np.random.default_rng(seed);S=rng.normal(size=(n,v))*.1;y=rng.integers(0,known,n,dtype=np.int64);C=rng.normal(size=(n,2,n))*.04
    logits=rng.normal(size=(n,2,v));z=np.exp(logits-logits.max(axis=-1,keepdims=True));E=-z/z.sum(axis=-1,keepdims=True);pt=np.column_stack([y,np.full(n,known-1,dtype=np.int64)])
    for j in range(n):E[j,0,y[j]]+=1.;E[j,1,known-1]+=1.
    if case=='ties':S[:]=0
    if case=='well_separated':S[:,known:]=-100
    if case=='hidden':S[:,known:]=.25
    return Input(tuple(f's{i}'for i in range(n)),tuple(range(v)),y,np.ascontiguousarray(S),np.ascontiguousarray(C),np.ones((n,2),np.float64),np.ascontiguousarray(E),np.ascontiguousarray(pt),tuple(i//(n//3)for i in range(n)),tuple(range(known)),'synthetic_oracle',tuple(hashlib.sha256(str(i).encode()).hexdigest()for i in range(n)),'0'*64)
class Tests(unittest.TestCase):
    def test_exact_oracle_controls(self):
        for case in ('random','ties','well_separated','hidden'):
            for seed in range(3):
                x=make(seed,case=case);a=choose(x,quota=2,top_k=4);b=choose(x,quota=2,method='dense')
                for key in ('chosen','receipts','before','after','objective'):self.assertEqual(a[key],b[key])
                self.assertEqual(a['certified_rows']+a['fallback_rows'],b['dense_candidate_cells']//x.baseline.shape[1]);self.assertFalse(a['execution_permitted'])
                if case=='well_separated':self.assertEqual(a['fallback_rows'],0);self.assertLess(a['score_cell_evaluations'],b['score_cell_evaluations'])
    def test_omitted_rival_fallback_and_more_than_float_tolerance(self):
        x=make(case='ties');S=x.baseline.copy();j=0;C=x.coefficients.copy();E=x.errors.copy();y=x.y.copy();C[:]=0;E[:]=0
        # Hidden omitted rival can become winner with negative coefficient × negative CE.
        # Force it outside a top-1 tie by using late column 256.
        C[j,0,:]=-1.;E[j,0,-1]=-1.;E[j,0,y[j]]=1.;S[:,y]=0
        x=dataclasses.replace(x,baseline=np.ascontiguousarray(S),coefficients=np.ascontiguousarray(C),errors=np.ascontiguousarray(E))
        ids=np.asarray(x.known_cols);rows,u=_top(S,ids,1);ext=_known_extrema(E,ids);m,c,f,_=_bounded_candidate(S,x,j,rows,u,ext);np.testing.assert_array_equal(m,_margin(S+_delta(x,j),y));self.assertEqual(f,len(y));self.assertEqual(c,0)
    def test_every_candidate_bounds_equal_direct_extreme_cases(self):
        for seed in range(5):
            x=make(seed,n=12,v=257);rng=np.random.default_rng(seed+100);S=x.baseline.copy();S[:,::3]=.1;S[:,1::7]=np.nextafter(.1,np.inf);C=x.coefficients.copy()*100
            x=dataclasses.replace(x,baseline=np.ascontiguousarray(S),coefficients=np.ascontiguousarray(C),gains=np.ascontiguousarray(rng.uniform(0,2,(len(x.sources),2))))
            for k in (1,8,32):
                rows,u=_top(S,np.asarray(x.known_cols),k);ext=_known_extrema(x.errors,np.asarray(x.known_cols))
                for j in range(len(x.sources)):
                    m,*_=_bounded_candidate(S,x,j,rows,u,ext);np.testing.assert_array_equal(m,_margin(S+_delta(x,j),x.y))
    def test_fast_margin_equals_dense_reference_with_ties(self):
        rng=np.random.default_rng(42)
        for n,v in ((1,2),(4,7),(36,257)):
            y=rng.integers(0,v,n,dtype=np.int64)
            for S in (rng.normal(size=(n,v)),np.zeros((n,v)),np.ones((n,v))):
                np.testing.assert_array_equal(_fast_margin(S,y),_margin(S,y))
                S[np.arange(n),y]=100.;np.testing.assert_array_equal(_fast_margin(S,y),_margin(S,y))
    def test_shortlist_can_change_utility(self):
        x=make(case='hidden');a=choose(x,quota=2,top_k=4);b=choose(x,quota=2,method='shortlist');self.assertNotEqual(a['before'],b['before'])
    def test_refuse_missing_malformed_or_budget(self):
        x=make()
        for bad in (dataclasses.replace(x,baseline=x.baseline[:,:8].copy()),dataclasses.replace(x,errors=x.errors[:,:,:-1].copy()),dataclasses.replace(x,source_receipt_shas=()),dataclasses.replace(x,phase_targets=x.phase_targets[:,::-1].copy()),dataclasses.replace(x,known_cols=()),dataclasses.replace(x,baseline_kind='actual_guessed'),dataclasses.replace(x,coefficients=x.coefficients[:,:,:-1].copy())):
            with self.assertRaises(ValueError):choose(bad,quota=2)
        with self.assertRaises(ValueError):choose(x,quota=2,byte_cap=1)
        with self.assertRaises(ValueError):choose(x,quota=8)
    def test_zero_effect_ties_source_order(self):
        x=make(case='ties');x=dataclasses.replace(x,coefficients=np.zeros_like(x.coefficients));a=choose(x,quota=2,top_k=2);b=choose(x,quota=2,method='dense');self.assertEqual(a['chosen'],b['chosen']);self.assertEqual(a['objective'],0.)
if __name__=='__main__':unittest.main()
