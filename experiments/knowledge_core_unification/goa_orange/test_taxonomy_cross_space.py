import unittest
import numpy as np
from .taxonomy_cross_space import parse_lineage,features,GeometryModel,FrequencyModel,exact_names,calibrate,evaluate,Candidate,group_weights,OpenLexicalTransfer
from .benchmark_taxonomy_cross_space import split_rows

class TaxonomyTests(unittest.TestCase):
    def test_explicit_rank_and_missing(self):
        x=parse_lineage('d__Archaea;p__P;c__C;o__O;f__F;g__;s__')
        self.assertEqual(x[-2],'');self.assertEqual(x[0],'Archaea');self.assertTrue(np.all(features(x[:6])[:32]==0))
        with self.assertRaises(ValueError):parse_lineage('d__Archaea;g__G')
    def test_frequency_backoff_and_alias_candidate(self):
        x=[('D','P','C','O','F','Alpha'),('D','P','C','O','F','Alpha'),('D','P','C','O','F','Beta')]
        y=[('D','P','C','O','F','A'),('D','P','C','O','F','A'),('D','P','C','O','F','B')]
        m=FrequencyModel(x,y,[0,0,1]);p=m.predict([x[0],('D','P','C','O','F','Gamma')]);self.assertEqual(p[0].label,'A');self.assertEqual(p[1].label,'A')
        self.assertEqual(exact_names([('D','P','C','O','F','Candidatus A')],{'A'},True)[0].label,'A')
        self.assertEqual(exact_names([('D','P','C','O','F','Novel')],{'A'},False)[0].label,'Novel')
    def test_group_weighting_and_calibration(self):
        np.testing.assert_allclose(group_weights([0,0,1]),[.25,.25,.5]);p=[Candidate('A',1.),Candidate('A',1.),Candidate('A',.1),Candidate('A',.1)]
        y=['A','A','B',''];g=[0,1,2,3];t=calibrate(p,y,g,min_groups=2);self.assertEqual(t,1.);e=evaluate(p,y,g,t);self.assertEqual(e['served_correct'],2);self.assertEqual(e['served_missing'],0)
    def test_local_parameter_budget_and_unknown_context_fallback(self):
        x=[];y=[];g=[]
        for i in range(24):
            for j in range(6):
                x.append(('D','P','C','O',f'F{i}',f'X{i}_{j}'));y.append(('D','Q','C','O',f'G{i}',f'Y{i}_{j}'));g.append(i*6+j)
        a=GeometryModel(x,y,g,'global');m=GeometryModel(x,y,g,'local')
        self.assertLessEqual(m.model_bytes,a.model_bytes);self.assertGreater(len(m.local),0);self.assertGreater(m.model_bytes,GeometryModel(x,y,g,'factorized').model_bytes);self.assertEqual(m.vocab_bytes,a.vocab_bytes)
        h=[('D','P','C','O','unseen','new')];b=GeometryModel(x,y,g,'factorized');np.testing.assert_array_equal(m.vector(h),b.vector(h));self.assertFalse(m.predict(h)[0].execution_permitted)
        low=GeometryModel(x,y,g,'lowrank',.01,rank=64);np.testing.assert_allclose(low.vector(h),a.vector(h),rtol=0,atol=1e-10)
        r=(m.model_bytes-64*8)//(2*64*8);self.assertLessEqual(GeometryModel(x,y,g,'lowrank',.01,rank=r).model_bytes,m.model_bytes)
    def test_species_and_whole_context_disjoint(self):
        rows=[]
        for i in range(30):
            for j in range(2):
                a=('D','P','C',f'O{i//3}',f'F{i//2}',f'G{i}',f'S{i}');b=('D','P','C',f'Q{i//3}',f'R{i//2}',f'T{i}',f'U{i}')
                rows.append((f'{i}-{j}',i,a,b))
        for scope in ('species','context'):
            parts,_,_=split_rows(rows,0,5,scope,42);groups=[{r[1]for r in p}for p in parts];self.assertFalse(any(a&b for i,a in enumerate(groups)for b in groups[i+1:]))
            if scope=='context':
                c=[{r[2][4]for r in p}for p in parts];self.assertFalse(any(a&b for i,a in enumerate(c)for b in c[i+1:]))

    def test_open_lexical_unseen_names_without_target_dictionary(self):
        x=[('D','P','C','O','F',f'Name{i}_A')for i in range(10)];y=[('D','P','C','O','F',f'Name{i}')for i in range(10)]
        m=OpenLexicalTransfer(x,y,np.arange(10));a=m.predict([('D','P','C','O','new','NeverSeen_A')])[0]
        self.assertEqual(a.label,'NeverSeen');self.assertFalse(a.execution_permitted);self.assertLessEqual(m.logical_bytes,40)
