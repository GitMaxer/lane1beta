import unittest
import numpy as np
from .joint_source_model import (TriangleProducer,run_joint_source_model,combined_bounds,coordinate_box,center_model,
    replay_model_wire,model_round_wire,apply_model_round)
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.triangular_facet_geometry import triangular_envelope
from ..goa_orange_integration.round_progressive_directed import replay_rounds
from ..goa_orange_geometry.progressive_model_precision import encode,D

def truth_score(t,x,p,m,s):
    y=((p@_SIMPLEX).reshape(len(p),D)-m)/s
    return center_model(t,'source','target').score(x[None,:],y,source_view='source',target_view='target')[0]

def audit(test,r,truth):
    lo=np.asarray(r.lower);hi=np.asarray(r.upper);gap=np.asarray(r.shared_gap_lower)
    test.assertTrue(np.all(lo<=truth));test.assertTrue(np.all(truth<=hi))
    delta=truth[:,None]-truth[None,:]
    test.assertTrue(np.all(gap<=delta),(float(np.max(gap-delta)),r.winner))
    if r.winner is not None:test.assertEqual(r.winner,int(np.argmin(truth)))
    test.assertIn(int(np.argmin(truth)),r.possible)

class JointSourceModelTests(unittest.TestCase):
 def test_adversarial_source_model_pair_bounds(self):
    checks=0;rat=0
    for seed in range(24):
        rng=np.random.default_rng(seed+2701);n=8;raw=rng.dirichlet(np.array([.3,1.,2.]),size=(n,6));raw[0,0]=(1.,0.,0.);raw[1,2]=(.5,.25,.25)
        x=rng.normal(size=D);m=rng.normal(0,.1,size=D);s=np.exp(rng.uniform(-2,2,size=D))
        t=np.r_[rng.normal(size=D*D),rng.random(D)*2]
        if seed%6==0:t*=1e-100
        if seed%7==0:t[-D:]=0.
        planes=encode(t,'column'if seed%2 else'block')
        for mode in ('full','missing'):
            p=raw.copy();depth=rng.integers(0,12,size=(n,6))
            if mode=='missing':p[np.arange(n),np.arange(n)%6]=np.nan;depth[np.arange(n),np.arange(n)%6]=0
            cells=tuple(triangular_envelope(v,d,engine='vectorized')for v,d in zip(p,depth))
            for tiers in (np.full(D+1,8),rng.choice((8,12,16),size=D+1),np.full(D+1,16)):
                theta,rad=planes.decode(tiers);ref=center_model(theta,'source','target')
                prep=PreparedDirectedScore(ref,x,m,s);b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells)
                z=combined_bounds(x,theta,rad,planes.max_ref,b.lower,b.upper,b.facet_width,lo,hi,np.ones(n,bool))
                truth=truth_score(t,x,raw,m,s);audit(self,z,truth)
                ctr=truth_score(theta,x,raw,m,s);self.assertTrue(np.all(np.asarray(b.lower)<=ctr));self.assertTrue(np.all(ctr<=np.asarray(b.upper)))
                oracle=prep.bounds(cells[seed%n]);self.assertLessEqual(oracle.lower,ctr[seed%n]);self.assertGreaterEqual(oracle.upper,ctr[seed%n]);rat+=1
                checks+=n*n-n
    self.assertEqual(checks,8064);self.assertEqual(rat,144)

 def test_wire_missing_and_nonanticipating(self):
    rng=np.random.default_rng(2781);p=rng.dirichlet(np.ones(3),size=(8,6));x=rng.normal(size=D);m=np.zeros(D);s=np.ones(D);t=np.r_[rng.normal(size=D*D),rng.random(D)]
    planes=encode(t,'column');truth=truth_score(t,x,p,m,s);b=p.copy();b[np.arange(8),np.arange(8)%6]=np.nan
    for policy in ('bulk16','fixed16','fixed8','joint'):
        prod=TriangleProducer(b);r=run_joint_source_model(x,m,s,planes,prod,source_view='source',target_view='target',budget_bits=8*6*2*4,policy=policy)
        audit(self,r,truth);self.assertTrue(all(r.depths[i][i%6]==0 for i in range(8)))
        self.assertFalse(r.execution_permitted);self.assertFalse(r.factual_match_verified)
        if policy!='bulk16':
            d,c,n=replay_rounds(r.cell_round_wire,8,6);self.assertEqual(tuple(tuple(map(int,v))for v in d),r.depths);self.assertEqual(tuple(tuple(map(int,v))for v in c),r.codes);self.assertEqual(n,r.cell_rounds)
            mt=replay_model_wire(r.model_wire,16 if policy=='fixed16'else 8);self.assertEqual(tuple(map(int,mt)),r.tiers)
    available=np.ones(8,bool);available[-1]=False
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p,available),source_view='source',target_view='target',budget_bits=384,policy='joint')
    self.assertEqual(r.status,'unavailable_candidate');self.assertIsNone(r.winner);self.assertIn(7,r.possible);self.assertFalse(r.actions)
    # First action cannot depend on unrevealed producer values.
    q=rng.dirichlet(np.ones(3),size=(8,6))
    a=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=384,policy='joint')
    z=run_joint_source_model(x,m,s,planes,TriangleProducer(q),source_view='source',target_view='target',budget_bits=384,policy='joint')
    self.assertTrue(a.actions and z.actions);self.assertEqual(a.actions[0],z.actions[0])
    # More strongly, compare policies until first differing reveal round.
    offa=offz=0
    for aa,zz in zip(a.actions,z.actions):
        self.assertEqual(aa,zz)
        if aa[0]=='model':continue
        n=2+2*len(aa[1]);wa=a.cell_round_wire[offa:offa+n];wz=z.cell_round_wire[offz:offz+n];offa+=n;offz+=n
        if wa!=wz:break
    for wire in (b'\x02\x01',b'\x01\xff',b'\x02\x01\x01',b'\x01\x01'*3):
        with self.assertRaises((ValueError,IndexError)):replay_model_wire(wire)
    with self.assertRaises(ValueError):model_round_wire((1,1))

 def test_near_tie_model_precision_and_shared_error(self):
    rng=np.random.default_rng(2791);p=rng.dirichlet(np.ones(3),size=(2,6));p[1]=p[0] # exact tie
    x=np.ones(D);m=np.zeros(D);s=np.ones(D);t=np.r_[rng.normal(size=D*D),rng.random(D)]
    planes=encode(t,'column')
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=2*6*2*8,policy='joint')
    self.assertIsNone(r.winner);self.assertEqual(r.possible,(0,1));self.assertGreater(r.model_rounds,0)
    # Distinct controlled near-tie with large irrelevant coefficient
    # scale: shared radius may require extra model precision.
    p=rng.dirichlet(np.ones(3),size=(4,6));x=np.zeros(D);x[0]=1.;t=np.zeros(D*D+D);T=t[:-D].reshape(D,D);T[1:,:]=8.;T[0,0]=.011;T[0,1]=.003
    planes=encode(t,'column');truth=truth_score(t,x,p,m,s)
    r=run_joint_source_model(x,m,s,planes,TriangleProducer(p),source_view='source',target_view='target',budget_bits=4*6*2*16,policy='joint')
    audit(self,r,truth);self.assertGreater(r.model_rounds,0)
    theta,rad=planes.decode(np.full(D+1,8));prep=PreparedDirectedScore(center_model(theta,'source','target'),x,m,s);cells=tuple(triangular_envelope(v,np.full(6,5))for v in p);b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells)
    with self.assertRaises(ValueError):combined_bounds(x,theta,-rad,planes.max_ref,b.lower,b.upper,b.facet_width,lo,hi,np.ones(4,bool))

 def test_coefficient_uncertainty_box_corners_independent_of_encoder(self):
    checks=0
    for seed in range(12):
        rng=np.random.default_rng(seed+27701);n=6;p=rng.dirichlet(np.ones(3),size=(n,6))
        # Admitted simplex boundary tolerance, independent of exact
        # triangular normalization used by the producer.
        p[0,0]*=1.+1e-11
        x=rng.normal(size=D);m=rng.normal(0,.1,size=D);s=np.exp(rng.uniform(-1,1,size=D))
        center=np.r_[rng.normal(size=D*D),1.+rng.random(D)];rad=rng.uniform(.01,.5,size=D+1);max_ref=float(np.max(abs(center))+max(rad))
        depth=rng.integers(0,12,size=(n,6));obs=p.copy();obs[1,2]=np.nan;depth[1,2]=0
        cells=tuple(triangular_envelope(v,d,engine='vectorized')for v,d in zip(obs,depth))
        prep=PreparedDirectedScore(center_model(center,'source','target'),x,m,s);b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells)
        z=combined_bounds(x,center,rad,max_ref,b.lower,b.upper,b.facet_width,lo,hi,np.ones(n,bool))
        for _ in range(16):
            residual=np.r_[(rng.choice((-1.,1.),size=(D,D))*rad[:-1][None]).ravel(),rng.choice((-1.,1.),size=D)*rad[-1]]
            t=center+residual;self.assertTrue((t[-D:]>=0).all());audit(self,z,truth_score(t,x,p,m,s));checks+=n*n-n
    self.assertEqual(checks,5760)
