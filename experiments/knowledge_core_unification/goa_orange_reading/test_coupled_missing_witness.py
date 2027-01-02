import unittest
from fractions import Fraction as F
import numpy as np
from .explicit_coupled_source import CoupledGroup,ExplicitSyntheticCoupledSource
from .coupled_simplex_quadratic import group_extrema,independent_group_extrema,group_score,group_vertex_geometry
from .coupled_missing_witness import prove_coupled,direct_coupled_oracle,validate_coupled_pairs
from .joint_source_model import D,FACES,center_model,coordinate_box,combined_bounds
from .missing_ambiguity_witness import direct_robust_oracle,prove_irreducible
from .current_exclusion_witness import make_current_exclusions
from ..goa_orange_integration.directed_score_bounds import PreparedDirectedScore
from ..goa_orange_integration.fast_directed_score_bounds import fast_bounds
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from ..goa_orange.cross_space import _SIMPLEX

class CoupledWitnessTests(unittest.TestCase):
 def setUp(self):
    self.rng=np.random.default_rng(3601);self.n=3;self.x=np.zeros(D);self.x[0]=1.;self.mean=np.zeros(D);self.scale=np.ones(D);self.groups=(CoupledGroup((0,1),((0,1,2),(0,1,2))),)
    self.p=self.rng.dirichlet(np.ones(3),size=(self.n,FACES));self.p[:,1]=self.p[:,0];self.p[0,2]=[1.,0.,0.];self.p[1:,2]=[0.,1.,0.]
    self.k=np.ones((self.n,FACES),bool);self.k[:,:2]=False;self.av=np.ones(self.n,bool);self.d=np.where(self.k,4,0)
 def source(self,points=None,groups=None,revision=1):
    return ExplicitSyntheticCoupledSource('controlled',revision,tuple('c'+str(i)for i in range(self.n)),self.groups if groups is None else groups,self.p if points is None else points)
 def test_analytic_and_independent_group_exact_random(self):
    for rep in range(60):
      perm=tuple(map(int,self.rng.permutation(3)));t=np.r_[self.rng.normal(size=D*D),self.rng.random(D)];m=self.rng.normal(size=D);s=self.rng.uniform(.1,2,D)
      if rep%4==0:t[-D:]=0.
      if rep%4==1:t[-D:]*=1e-100
      prep=PreparedDirectedScore(center_model(t,'source','target'),self.rng.normal(size=D),m,s)
      f=(0,1,2);ps=((0,1,2),perm,(2,0,1));r=group_extrema(prep,f,ps);self.assertEqual((r.minimum,r.maximum),independent_group_extrema(prep,f,ps))
      vertices=group_vertex_geometry(prep,f,ps)
      for i in range(6):
       for j in range(6-i):
        q=(F(5-i-j,5),F(i,5),F(j,5));v=group_score(q,prep,f,vertices);self.assertTrue(r.minimum<=v<=r.maximum)
 def test_cancellation_product_overrefusal_under_coupling(self):
    owner=self.source();receipt,cells=owner.issue(self.k,self.av,self.d,'source','target')
    t=np.zeros(D*D+D);t[0]=5.;t[2]=-5.;t[4]=1.;rad=np.zeros(D+1)
    p=owner.audit_known(receipt);o=direct_coupled_oracle(p,self.k,self.av,self.groups,self.x,t,self.mean,self.scale,'source','target')
    self.assertEqual(o.winner,0)
    product=direct_robust_oracle(self.x,t,p,self.mean,self.scale,self.av,'source','target');self.assertIsNone(product.winner)
    prep=PreparedDirectedScore(center_model(t,'source','target'),self.x,self.mean,self.scale);b=fast_bounds(prep,cells);lo,hi=coordinate_box(prep,cells);bounds=combined_bounds(self.x,t,rad,5.,b.lower,b.upper,b.facet_width,lo,hi,self.av)
    self.assertIsNone(bounds.winner)
    codes=np.array([c.codes for c in cells]);ctx=make_current_exclusions(bounds,prep,self.x,t,rad,5.,(self.d,codes),self.k,self.av,'source','target')
    prod=prove_irreducible(prep,self.x,t,rad,5.,cells,self.k,self.av,engine='gated_interior',current_prefix=(self.d,codes),current_context=(ctx,'source','target'))
    self.assertTrue(prod.certified)
    r=prove_coupled(owner,receipt,cells,self.x,t,rad,5.,self.mean,self.scale);self.assertFalse(r.certified);self.assertEqual(r.status,'coupled_unresolved')
    truth=center_model(t,'source','target').score(self.x[None,:],(self.p@_SIMPLEX).reshape(self.n,D),source_view='source',target_view='target')[0]
    self.assertTrue(np.all(np.asarray(o.lower)<=truth));self.assertTrue(np.all(truth<=np.asarray(o.upper)))
 def test_reinforcing_permutation_interior_and_legal_pairs(self):
    for mode in ('reinforce','interior','permute'):
      p=self.p.copy();g=self.groups;t=np.zeros(D*D+D)
      if mode=='reinforce':t[0]=t[2]=1.
      elif mode=='interior':t[-D:-D+4]=1.
      else:g=(CoupledGroup((0,1),((0,1,2),(2,0,1))),);p[:,1]=p[:,0][:,[2,0,1]];t[0]=2.;t[2]=.2
      owner=self.source(p,g);receipt,cells=owner.issue(self.k,self.av,self.d,'source','target');known=owner.audit_known(receipt);rad=np.full(D+1,.0001)
      r=prove_coupled(owner,receipt,cells,self.x,t,rad,max(1.,np.max(abs(t))),self.mean,self.scale);self.assertTrue(r.certified)
      o=direct_coupled_oracle(known,self.k,self.av,g,self.x,t,self.mean,self.scale,'source','target');self.assertIsNone(o.winner)
      gaps=validate_coupled_pairs(known,self.k,g,r,self.x,t,self.mean,self.scale,'source','target');self.assertEqual(len(gaps),self.n)
 def test_scope_and_tamper_mixed_full_unavailable(self):
    owner=self.source();t=np.zeros(D*D+D);t[0]=1.;rad=np.zeros(D+1)
    k=self.k.copy();k[0,0]=True;receipt,cells=owner.issue(k,self.av,np.where(k,4,0),'source','target');r=prove_coupled(owner,receipt,cells,self.x,t,rad,1.,self.mean,self.scale);self.assertEqual(r.status,'mixed_observed_coupling_unsupported');self.assertFalse(r.certified)
    k=np.ones_like(k);receipt,cells=owner.issue(k,self.av,np.where(k,4,0),'source','target');self.assertEqual(prove_coupled(owner,receipt,cells,self.x,t,rad,1.,self.mean,self.scale).status,'full_observed_no_witness')
    a=self.av.copy();a[0]=False;k=self.k&a[:,None];receipt,cells=owner.issue(k,a,np.where(k,4,0),'source','target');self.assertEqual(prove_coupled(owner,receipt,cells,self.x,t,rad,1.,self.mean,self.scale).status,'unavailable_candidate')
    receipt,cells=owner.issue(self.k,self.av,self.d,'source','target')
    with self.assertRaises(ValueError):prove_coupled(self.source(revision=2),receipt,cells,self.x,t,rad,1.,self.mean,self.scale)
    bad=list(cells);d=list(bad[0].depths);c=list(bad[0].codes);c[2]=(c[2]+1)%(1<<(2*d[2]));bad[0]=TriangleEnvelope(tuple(d),tuple(c))
    with self.assertRaises(ValueError):prove_coupled(owner,receipt,tuple(bad),self.x,t,rad,1.,self.mean,self.scale)
    p=self.p.copy();p[0,1]=[1.,0.,0.]
    with self.assertRaises(ValueError):self.source(p)
    object.__setattr__(receipt,'scope_sha','x')
    with self.assertRaises(ValueError):owner.audit_known(receipt)
    with self.assertRaises(ValueError):prove_coupled(owner,receipt,cells,self.x,t,rad,1.,self.mean,self.scale)
