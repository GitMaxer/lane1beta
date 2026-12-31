import copy
from hashlib import sha256
import unittest
from .panel import make_manifest,score_panel

class ProspectivePanel(unittest.TestCase):
    def setUp(self):
        self.cohort=(("old A","white"),("old B","black"))
        self.manifest=make_manifest(self.cohort,lambda s:[1 if s=="white" else 2])
        self.rows=[dict(source=key,target=list(target),free_ids=list(target),
                   free_eos=True,finish="learned_eos",free_correct=False)
                   for key,target in self.manifest.items()]
    def test_exact_recomputed_and_false_convenience_ignored(self):
        self.assertEqual(score_panel(self.rows,self.manifest),2)
        r=copy.deepcopy(self.rows);r[0]["free_ids"]=[9];r[0]["free_correct"]=True
        self.assertEqual(score_panel(r,self.manifest),1)
    def test_target_or_source_substitution_fails(self):
        for key,val in (("target",[9]),("source",sha256(b"foreign").hexdigest()),
                        ("free_ids",[True]),("free_ids",[50256]),("free_eos",1)):
            r=copy.deepcopy(self.rows);r[0][key]=val
            with self.assertRaises(ValueError):score_panel(r,self.manifest)
    def test_duplicate_and_missing_rejected(self):
        for rows in ([self.rows[0]], [self.rows[0],self.rows[0]]):
            with self.assertRaises(ValueError):score_panel(rows,self.manifest)
    def test_forced_eos_is_not_natural(self):
        r=copy.deepcopy(self.rows);r[0]["finish"]="forced_eos"
        self.assertEqual(score_panel(r,self.manifest),1)
if __name__=="__main__":unittest.main()
