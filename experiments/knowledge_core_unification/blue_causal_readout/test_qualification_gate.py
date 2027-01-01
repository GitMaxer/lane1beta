import unittest
from qualification_gate import EOS, audit, summary
def row(key,prompt,answer,ids,finish='learned_eos',**kw):
    return dict(key=key,prompt=prompt,expected=answer,ids=ids,finish=finish,**kw)
def panel():
    return [row('a.same','a',[1,2,EOS],[1,2,EOS],port_windows=[1],legacy_witness=[False]),
            row('b.same','b',[1,3,EOS],[1,3,EOS],port_windows=[1],legacy_witness=[False])]
def receipt():
    p=panel()
    return dict(schema='native_knowledge_consolidation.v1',origin='actual_cpu_flat',vocabulary=50257,
                seed=1,arm='CB',qualification=p,raw_stock=p,pre=p,final=p,sensory_policy='typed_source_independent')
class TestGate(unittest.TestCase):
    def test_exact_pair(self):
        self.assertEqual(summary(panel())['both_exact'],1)
        self.assertEqual(summary(panel())['both_first'],1)
    def test_wrong_continuation(self):
        p=panel();p[1]['ids']=[1,2,EOS]
        s=summary(p);self.assertEqual(s['both_first'],1);self.assertEqual(s['both_exact'],0)
    def test_forced_eos(self):
        p=panel();p[1]['finish']='max_tokens'
        self.assertEqual(summary(p)['both_exact'],0)
    def test_one_token_targets_excluded(self):
        p=panel();p[0]['expected']=[1,EOS];p[0]['ids']=[1,EOS]
        self.assertEqual(summary(p)['pairs'],1)
        self.assertEqual(summary(p)['lexical_pairs'],0)
    def test_empty_eos(self):
        p=panel();p[0]['ids']=[EOS]
        self.assertEqual(summary(p)['eos_without_content'],1)
    def test_not_checkpoint(self):
        a=audit(receipt());self.assertTrue(a['raw_autonomous_qualified']);self.assertFalse(a['ready_for_causal_native_ASAP'])
    def test_missing_raw(self):
        r=receipt();r['raw_stock']=[]
        self.assertFalse(audit(r)['raw_autonomous_qualified'])
    def test_claimed_qualification_not_enough(self):
        r=receipt();r['prequalified']=True;r['qualification'][1]['ids']=[1,2,EOS]
        self.assertFalse(audit(r)['legacy_qualified'])
    def test_malformed_eos_and_duplicate_evidence_refused(self):
        for changed in ({'expected':[1,2]}, {'expected':[1,EOS,2,EOS]}, {'ids':[1,2]}, {'ids':[1,True,EOS]}, {'ids':[1,50257,EOS]}):
            p=panel();p[0].update(changed)
            with self.assertRaises(ValueError):summary(p)
        with self.assertRaises(ValueError):summary(panel()+[panel()[0]])
    def test_invalid_vocab(self):
        r=receipt();r['vocabulary']=12
        with self.assertRaises(ValueError):audit(r)
if __name__=='__main__':unittest.main()
