import unittest
import numpy as np
from semantic_atlas import PairSchema
from semantic_genome import Gene,Chart
from morphogenesis import Evidence
from functional_subspace_reference import column_basis,module_proof,atom_bank,fit_abstraction,qualified_fit_abstraction,GENE_TOL

def fixture(seed,full_rank=False):
 rng=np.random.default_rng(seed);schema=PairSchema(tuple(f'slot:{i:02}'for i in range(6)),.002);pin=f'rfc17-reference:{seed}';fs=tuple((j,)for j in range(8))
 basis=rng.uniform(-.7,.7,(8,2));decs=(np.array([[1.,.5,-.4],[.2,-.8,1.]]),np.array([[-.3,1.,.7],[.8,.4,-.9]]));gs=[]
 for i,d in enumerate(decs):
  w=rng.normal(size=(8,3))if full_rank else basis@d
  if i and not full_rank:w[-1,-1]+=1e-8
  gs.append(Gene(schema,pin,fs,rng.uniform(-.2,.2,8),np.ones(8),w))
 genes={g.id:g for g in gs};charts=tuple(Chart(schema,pin,(g.id,),np.ones(1),np.zeros(3),.005,1.,(),'import')for g in gs)
 return rng,schema,pin,fs,basis,genes,charts
class Test(unittest.TestCase):
 def test_exact_module_numeric_bound_and_cost(self):
  rng,schema,pin,fs,basis,genes,charts=fixture(1753);p=module_proof(genes,tuple(genes));self.assertIsNotNone(p);self.assertEqual((p.raw_macs,p.factored_macs),(48,28));self.assertEqual(p.basis.shape,(8,2))
  x=rng.choice([-1.,1.],size=(4096,8));y=(x@p.basis)@p.decoder+p.offset
  for i,k in enumerate(p.keys):self.assertLessEqual(np.max(abs(y[:,i*3:(i+1)*3]-genes[k].contribute(x))),p.bounds[i]);self.assertLessEqual(p.bounds[i],GENE_TOL)
  self.assertFalse(p.basis.flags.writeable);self.assertFalse(p.decoder.flags.writeable)
 def test_full_rank_negative_and_frozen_atom_identity(self):
  *_,genes,charts=fixture(1759,True);self.assertIsNone(module_proof(genes,tuple(genes)))
  *_,genes,charts=fixture(1759);bank=atom_bank(genes);self.assertEqual(len(bank),2)
  for a in bank:
   v=genes[a.source].weights[:,a.column]/genes[a.source].scale;np.testing.assert_array_equal(a.vector,v/max(abs(v)));self.assertFalse(a.vector.flags.writeable)
  self.assertEqual(tuple(a.id for a in bank),tuple(a.id for a in atom_bank(dict(reversed(list(genes.items()))))))
 def test_frozen_atom_fit_independent_held_rows(self):
  rng,schema,pin,fs,basis,genes,charts=fixture(1801);D=np.array([[.4,-.9,.2],[1.2,.5,-.7]])
  def world(tag,n):
   q=rng.integers(-500,501,size=(n,8));x=q*schema.step;y=(x@basis)@D+np.array([.3,-.4,.1]);return Evidence(tag,tag,tuple(f'{tag}:{j}'for j in range(n)),tuple(range(8)),q,y)
  tr=[world('train-0',32),world('train-1',32)];sv=[world('select-0',32),world('select-1',32)];held=world('untouched',128)
  rr=fit_abstraction(genes,charts,tr,sv,schema,pin);self.assertIsNotNone(rr);_,_,chart,gene,_,detail=rr
  x=held.codes[:,[f[0]for f in gene.features]]*schema.step;y=gene.contribute(x)+chart.bias
  self.assertLess(float(np.mean((held.future-y)**2)),.002);self.assertEqual(detail['fit_rows'],64);self.assertEqual(detail['selection_rows'],64);self.assertLessEqual(detail['coefficients'],9)
 def test_detached_scope_and_source_partition_guards(self):
  rng,schema,pin,fs,basis,genes,charts=fixture(1801);D=np.array([[.4,-.9,.2],[1.2,.5,-.7]])
  def world(tag):
   q=rng.integers(-500,501,size=(16,8));x=q*schema.step;y=(x@basis)@D;return Evidence(tag,tag,tuple(f'{tag}:{j}'for j in range(16)),tuple(range(8)),q,y)
  tr=[world('train')];sv=[world('select')];self.assertIsNotNone(qualified_fit_abstraction(genes,charts,tr,sv,schema,pin))
  with self.assertRaises(ValueError):qualified_fit_abstraction(genes,charts,tr,tr,schema,pin)
  g=next(iter(genes.values()));foreign=Gene(schema,'foreign',g.features,g.center,g.scale,np.eye(8,3))
  mixed={**genes,foreign.id:foreign};self.assertTrue(any(a.source==foreign.id for a in atom_bank(mixed)))
  with self.assertRaises(ValueError):qualified_fit_abstraction(mixed,charts,tr,sv,schema,pin)
 def test_degenerate_basis_and_duplicate_keys(self):
  self.assertEqual(column_basis(np.zeros((8,3))),());self.assertEqual(column_basis(np.full((8,3),float('nan'))),())
  *_,genes,charts=fixture(1807);k=next(iter(genes));self.assertIsNone(module_proof(genes,(k,k)))
if __name__=='__main__':unittest.main()
