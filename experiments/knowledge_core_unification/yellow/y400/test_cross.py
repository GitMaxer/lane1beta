import copy,unittest
from .cross import check
class Test(unittest.TestCase):
 def test_frozen_fit_and_changed_wording(self):
    r=dict(source='s',mode='keyed',context='A',snapshot='trained_calibrated',kind='held',resolved={'key':['s']},drive_source='s',drive=[[1],[2]],configured_mass=2,cue='first',ids=[1]);c={'capture':{'manifest':{'seed':25301},'arms':{'factor':{'read':[r],'budgets':{'s':[1]},'owner':'fixed','operator':'M'}}}}
    d=copy.deepcopy(c);d['capture']['arms']['factor']['read'][0].update(cue='second',ids=[2]);self.assertEqual(check(c,d)['held_wording_changes'],1)
    for mutation in ('owner','operator','budgets','same_wording','route'):
     x=copy.deepcopy(d);a=x['capture']['arms']['factor']
     if mutation in ('owner','operator','budgets'):a[mutation]='wrong'
     elif mutation=='same_wording':a['read'][0]['ids']=[1]
     else:a['read'][0]['resolved']={'key':['wrong']}
     with self.assertRaises(ValueError):check(c,x)
if __name__=='__main__':unittest.main()
