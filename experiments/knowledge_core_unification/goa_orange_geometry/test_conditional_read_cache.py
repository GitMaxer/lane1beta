import unittest
import numpy as np
from .geometry import EffectBatch,ProductChart
from .conditional_curvature import ConditionalCurvatureMetric
from .conditional_read_cache import ConditionalReadPin,ConditionalPreparedBank,pinned_direct,pinned_direct_strong,ephemeral_score

SIG=((-1.,0.,0.),(1.,0.,0.),(0.,0.,0.));VERSION='read-cache-fixture'


def points(rng,n,dims):
    out=[]
    for d in dims:
        x=rng.normal(size=(n,d));x/=np.linalg.norm(x,axis=1,keepdims=True)
        out.append(x*rng.uniform(.05,1.1,size=(n,1)))
    return np.concatenate(out,axis=-1)


def batch(seed,prefix,dims,*,pure=True,n=360):
    rng=np.random.default_rng(seed);x=points(rng,n,dims);y=points(rng,n,dims)
    c=np.eye(3)[rng.integers(0,3,n)] if pure else rng.dirichlet(np.ones(3),size=n)
    w=np.array([[1.7,.3,.2],[1.5,.4,.7],[1.2,.4,.1]])
    obs=np.stack([ProductChart(dims,s).squared_components(x,y)@w[i] for i,s in enumerate(SIG)],axis=1)
    target=np.sum(c*obs,axis=1)
    return EffectBatch(x,y,c,target,tuple(f'{prefix}:e:{i}' for i in range(n)),tuple(f'{prefix}:g:{i//4}' for i in range(n)),VERSION)


def fixture(dims):
    fit=batch(51201,'fit',dims);pure=batch(51203,'pure',dims);mixed=batch(51207,'mixed',dims,pure=False)
    model=ConditionalCurvatureMetric.fit(dims,SIG,fit,ridge=1e-10)
    return model,ConditionalReadPin.bind(model,fit,pure,mixed),fit,pure,mixed


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model,cls.pin,cls.fit,cls.pure,cls.mixed=fixture((2,2,2))

    def check_arms(self,model,pin,query,raw,context):
        ids=tuple(f'row:{i}' for i in range(len(raw)))
        bank=ConditionalPreparedBank(model,pin,raw,ids,source_version=VERSION,pin_digest=pin.digest)
        a=pinned_direct(model,pin,query,raw,context,source_version=VERSION,pin_digest=pin.digest)
        strong=pinned_direct_strong(model,pin,query,raw,context,source_version=VERSION,pin_digest=pin.digest)
        b=ephemeral_score(model,pin,query,raw,context,source_version=VERSION,pin_digest=pin.digest)
        c=bank.score(query,context,source_version=VERSION,pin_digest=pin.digest,bank_digest=bank.bank_sha256)
        np.testing.assert_array_equal(a,strong);np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
        return bank

    def test_exact_width_and_context_regimes(self):
        for dims in ((24,24,16),(96,96,64),(192,192,128)):
            model,pin,*_=fixture(dims);rng=np.random.default_rng(51511)
            raw=points(rng,256,dims);q=points(rng,256,dims);q[0]=raw[0]
            for context in ([.3,.3,.4],[1,0,0],[.5,0,.5],rng.dirichlet(np.ones(3),size=256)):
                self.check_arms(model,pin,q[0],np.asfortranarray(raw),context)
                self.check_arms(model,pin,q,raw,context)

    def test_resident_bytes_and_immutable_bank(self):
        raw=points(np.random.default_rng(51531),44,(2,2,2));bank=self.check_arms(self.model,self.pin,raw[0],raw,[.3,.4,.3])
        self.assertEqual(bank.raw_numeric_nbytes,raw.nbytes)
        self.assertEqual(bank.radial_keys,((0,-1.),(0,1.)))
        self.assertEqual(bank.numeric_nbytes,raw.nbytes+len(raw)*2*(2*8+1))
        self.assertEqual(bank.invalid_rows_by_radial_key,{(0,-1.):0,(0,1.):0})
        with self.assertRaises(ValueError):bank._blocks[0].setflags(write=True)
        with self.assertRaises(ValueError):bank._radials[0][1].valid.setflags(write=True)

    def test_zero_share_and_active_invalid_row_preserved(self):
        rng=np.random.default_rng(51537);raw=points(rng,64,(2,2,2));raw[0,:2]=[1.58,0.];q=points(rng,64,(2,2,2));context=rng.dirichlet(np.ones(3),size=64);context[0]=[.7,0.,.3]
        bank=self.check_arms(self.model,self.pin,q,raw,context)
        self.assertEqual(bank.invalid_rows_by_radial_key[(0,1.)],1)
        for bad in ([.5,1e-9,.5-1e-9],[.2,.6,.2]):
            c=context.copy();c[0]=bad
            with self.assertRaises(ValueError):pinned_direct(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest)
            with self.assertRaises(ValueError):pinned_direct_strong(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest)
            with self.assertRaises(ValueError):ephemeral_score(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest)
            with self.assertRaises(ValueError):bank.score(q,c,source_version=VERSION,pin_digest=self.pin.digest,bank_digest=bank.bank_sha256)
        q[0,:2]=[1.58,0.]
        self.check_arms(self.model,self.pin,q,raw,context)
        with self.assertRaises(ValueError):bank.score(q,[.4,.4,.2],source_version=VERSION,pin_digest=self.pin.digest,bank_digest=bank.bank_sha256)

    def test_hyperbolic_radius_and_subprecision_guards(self):
        rng=np.random.default_rng(51539);raw=points(rng,24,(2,2,2));q=points(rng,24,(2,2,2));raw[0,:2]=[21.,0.];raw[1,:2]=[1e-180,0.]
        context=np.repeat([[.4,.3,.3]],len(raw),axis=0);context[:2]=[0.,0.,1.]
        bank=self.check_arms(self.model,self.pin,q,raw,context)
        self.assertEqual(bank.invalid_rows_by_radial_key[(0,-1.)],2)
        self.assertEqual(bank.invalid_rows_by_radial_key[(0,1.)],2)
        for row in (0,1):
            c=context.copy();c[row]=[1e-9,0.,1-1e-9]
            for call in (lambda:pinned_direct(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest),lambda:pinned_direct_strong(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest),lambda:ephemeral_score(self.model,self.pin,q,raw,c,source_version=VERSION,pin_digest=self.pin.digest),lambda:bank.score(q,c,source_version=VERSION,pin_digest=self.pin.digest,bank_digest=bank.bank_sha256)):
                with self.assertRaises(ValueError):call()
        badq=q.copy();badq[3,0]=np.inf
        with self.assertRaises(ValueError):bank.score(badq,context,source_version=VERSION,pin_digest=self.pin.digest,bank_digest=bank.bank_sha256)

    def test_full_fit_cal_bank_pin_refusals(self):
        raw=points(np.random.default_rng(51541),16,(2,2,2));ids=tuple(f'row:{i}' for i in range(len(raw)));p=self.pin
        bank=ConditionalPreparedBank(self.model,p,raw,ids,source_version=VERSION,pin_digest=p.digest)
        newraw=raw.copy();newraw[0,0]+=1e-4;other=ConditionalPreparedBank(self.model,p,newraw,ids,source_version=VERSION,pin_digest=p.digest)
        self.assertNotEqual(bank.bank_sha256,other.bank_sha256)
        changed=EffectBatch(self.mixed.left,self.mixed.right,self.mixed.context,self.mixed.effect_squared+1e-4,self.mixed.evidence_ids,self.mixed.source_groups,VERSION)
        newpin=ConditionalReadPin.bind(self.model,self.fit,self.pure,changed);self.assertNotEqual(newpin.digest,p.digest)
        for source,pid,bid in (('stale',p.digest,bank.bank_sha256),(VERSION,newpin.digest,bank.bank_sha256),(VERSION,p.digest,other.bank_sha256)):
            with self.assertRaises(ValueError):bank.score(raw[0],[1,0,0],source_version=source,pin_digest=pid,bank_digest=bid)
        newmodel=ConditionalCurvatureMetric(self.model.charts,self.model.weights+.01,VERSION,self.model.evidence_ids,self.model.evidence_digest)
        with self.assertRaises(ValueError):ConditionalPreparedBank(newmodel,p,raw,ids,source_version=VERSION,pin_digest=p.digest)
        with self.assertRaises(ValueError):ConditionalReadPin.bind(self.model,self.fit,self.fit,self.mixed)
        with self.assertRaises(ValueError):ConditionalReadPin.bind(self.model,self.fit,self.pure,batch(51543,'other-pure',(2,2,2)))
        with self.assertRaises(ValueError):ConditionalPreparedBank(self.model,p,raw,ids[:-1],source_version=VERSION,pin_digest=p.digest)
        raw[0,0]=np.inf
        with self.assertRaises(ValueError):ConditionalPreparedBank(self.model,p,raw,ids,source_version=VERSION,pin_digest=p.digest)

    def test_zero_curvature_bank_and_single_group_fast_path(self):
        fit=batch(51601,'flat-fit',(2,2,2));pure=batch(51603,'flat-pure',(2,2,2));mixed=batch(51607,'flat-mixed',(2,2,2),pure=False)
        model=ConditionalCurvatureMetric.fit((2,2,2),((0.,0.,0.),)*3,fit)
        pin=ConditionalReadPin.bind(model,fit,pure,mixed)
        raw=points(np.random.default_rng(51611),16,(2,2,2));bank=self.check_arms(model,pin,raw[0],raw,[.3,.3,.4])
        self.assertEqual(bank.numeric_nbytes,raw.nbytes);self.assertEqual(bank.radial_keys,())

if __name__=='__main__':unittest.main()
