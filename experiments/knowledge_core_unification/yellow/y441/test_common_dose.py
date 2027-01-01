import unittest
from itertools import product
from fractions import Fraction
from dataclasses import replace
import numpy as np
if __package__:
 from .common_dose import allocate_common,DEFAULT_MAX_SHIFT
else:
 from common_dose import allocate_common,DEFAULT_MAX_SHIFT


def oracle_arm(x,q,radius):
    # Independent reference enumerates positive FP32 bit neighbors directly,
    # then all Cartesian tuples (no DP, no suffix pruning).
    idx=np.flatnonzero(q>0);options=[]
    for i in idx:
        bit=int(np.asarray(q[i]).view(np.uint32));opts=[]
        for k in range(-radius,radius+1):
            if not 0<bit+k<0x7f800000:continue
            v=np.asarray(bit+k,dtype=np.uint32).view(np.float32).item()
            vv=np.float32(v)
            if (np.float32(x[i]+vv)-x[i])==vv:
                off=Fraction(float(vv))-Fraction(float(q[i]));opts.append((k,off))
        options.append(opts)
    results=[]
    for combo in product(*options):
        ks=tuple(k for k,o in combo);offset=sum((o for k,o in combo),Fraction());cost=sum((o*o for k,o in combo),Fraction())
        results.append((offset,cost,ks))
    return results


class Test(unittest.TestCase):
    def test_literal_cartesian_oracle(self):
        rng=np.random.default_rng(128)
        n_match=n_shift=n_refuse=0
        for i in range(120):
            qa=rng.choice(np.array([.025,.05,.1,.2,.3],np.float32),size=3);qb=qa[::-1].copy()
            xa=rng.choice(np.array([.0,.01,.125,.25,.5,1.],np.float32),size=3);xb=rng.choice(np.array([.0,.01,.125,.25,.5,1.],np.float32),size=3)
            radius=i%4;bound=DEFAULT_MAX_SHIFT if i%2 else Fraction(1,2**28)
            opts=[]
            for a,b in product(oracle_arm(xa,qa,radius),oracle_arm(xb,qb,radius)):
                if a[0]==b[0] and abs(a[0])<=bound:opts.append((abs(a[0]),a[1]+b[1],a[0],a[2],b[2]))
            result=allocate_common(xa,qa,xb,qb,scope='offline_witness',radius=radius,max_total_shift=bound)
            if not opts:
                self.assertEqual(result.status,'no_common_total');self.assertIsNone(result.allocations);n_refuse+=1
            else:
                e=min(opts);self.assertEqual((abs(result.common-result.target),result.squared_distortion,result.common-result.target,*result.steps),e)
                for x,q,a in ((xa,qa,result.allocations[0]),(xb,qb,result.allocations[1])):
                    self.assertTrue(np.array_equal(a>0,q>0));self.assertTrue(np.array_equal((x+a)-x,a));self.assertFalse(a.flags.writeable)
                if e[0]==0:n_match+=1
                else:n_shift+=1
        self.assertGreater(n_match,0);self.assertGreater(n_shift,0);self.assertGreater(n_refuse,0)
        print('oracle',n_match,n_shift,n_refuse)
    def test_known_nearest_total(self):
        qa=np.array([.1,0.,-0.],dtype=np.float32);qb=qa.copy();xa=np.array([.125,0.,0.],np.float32);xb=np.array([.5,0.,0.],np.float32)
        r=allocate_common(xa,qa,xb,qb,scope='anchor_only');self.assertEqual(r.status,'nearest_common')
        self.assertEqual(r.common-r.target,Fraction(3,2**27));self.assertEqual(r.squared_distortion,2*Fraction(3,2**27)**2);self.assertEqual(r.steps,((3,),(3,)))
        self.assertTrue(np.array_equal(r.verify_current(0,xa,qa),r.allocations[0]));self.assertTrue(np.array_equal(r.verify_current(1,xb,qb),r.allocations[1]))
        self.assertEqual(qa[2].view(np.uint32),r.allocations[0][2].view(np.uint32))
        reverse=allocate_common(xb,qb,xa,qa,scope='anchor_only');self.assertEqual(reverse.common,r.common);self.assertEqual(reverse.squared_distortion,r.squared_distortion)
        with self.assertRaises(ValueError):r.verify_current(0,xa+np.float32(.1),qa)
        with self.assertRaises(ValueError):replace(r,steps=((0,),(3,))).verify_current(0,xa,qa)
        off=allocate_common(xa,qa,xb,qb,scope='offline_witness')
        with self.assertRaises(ValueError):off.verify_current(0,xa,qa)
        self.assertEqual(allocate_common(xa,qa,xb,qb,scope='offline_witness',max_total_shift=Fraction(0)).status,'no_common_total')
    def test_state_limit_and_input_invalid(self):
        q=np.array([.1,.2],np.float32);a=np.array([.125,.25],np.float32);b=np.array([.5,.5],np.float32)
        r=allocate_common(a,q,b,q,scope='offline_witness',state_limit=1);self.assertEqual(r.status,'bounded_refusal');self.assertIsNone(r.allocations)
        for kw in ({'radius':33},{'max_total_shift':.00001},{'scope':'live_treated'},{'state_limit':0}):
            args=dict(xa=a,qa=q,xb=b,qb=q,scope='offline_witness');args.update(kw)
            with self.assertRaises(ValueError):allocate_common(**args)
        with self.assertRaises(ValueError):allocate_common(a,q,b,q*2,scope='offline_witness')
        with self.assertRaises(ValueError):allocate_common(a.astype('f8'),q,b,q,scope='offline_witness')
        with self.assertRaises(ValueError):allocate_common(a,q,np.array([np.nan,0],np.float32),q,scope='offline_witness')
    def test_empty_support_and_subnormal(self):
        q=np.zeros(2,dtype=np.float32);a=np.array([1.,-2.],np.float32);b=a[::-1].copy()
        r=allocate_common(a,q,b,q,scope='anchor_only');self.assertEqual(r.status,'exact_target');self.assertEqual(r.common,Fraction(0));self.assertEqual(r.squared_distortion,Fraction(0))
        tiny=np.nextafter(np.float32(0.),np.float32(1.));q=np.array([tiny,0],np.float32);a=np.zeros_like(q)
        r=allocate_common(a,q,a,q,scope='anchor_only');self.assertEqual(r.common,Fraction(1,2**149));self.assertTrue(np.array_equal(r.allocations[0],q))
        r=allocate_common(np.ones_like(q),q,np.ones_like(q),q,scope='offline_witness');self.assertEqual(r.status,'no_common_total')

if __name__=='__main__':unittest.main()
