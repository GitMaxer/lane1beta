"""Portable compact receipt audit (no native raw weights or ticks)."""
import json,unittest
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
CAL=(28411,28413,28417,28419,28421,28423,28427,28429)
HELD=(28431,28433,28437,28439,28441,28443,28447,28449)
root=Path(__file__).parent
ca=json.loads((root/'cal_seal.json').read_text());he=json.loads((root/'held_summary.json').read_text())
def body(r):return digest({k:v for k,v in r.items() if k!='sha'})==r['sha']
class Tests(unittest.TestCase):
 def test_original_seals(self):
  self.assertTrue(body(ca));self.assertTrue(body(ca['cal_seal']));self.assertTrue(body(he));self.assertEqual(he['cal_receipt_sha'],ca['sha']);self.assertEqual(he['result']['cal_seal_sha'],ca['cal_seal']['sha']);self.assertFalse(ca['held_opened'])
 def test_attempted_denominator_and_support(self):
  cm=ca['cal_meta'];hm=he['held_meta'];self.assertEqual(tuple(m['seed'] for m in cm),CAL);self.assertEqual(tuple(m['seed'] for m in hm),HELD);self.assertTrue(all(m['eligible'] and m['receivers']==128 and m['physical_ticks']==92 and m['observed_ticks']==64 for m in cm+hm));self.assertEqual(he['combined_committed_ticks'],1472);self.assertEqual(ca['cal_speculative_ticks']+he['held_speculative_ticks'],0)
  counts={k:sum(m['support'][k] for m in cm+hm) for k in ('tp','tn','fp','fn')};self.assertEqual(counts,dict(tp=1108,tn=2988,fp=0,fn=0))
 def test_exact_gate_refusal_and_no_authority(self):
  r=he['result'];self.assertTrue(ca['cal_seal']['cal_gate']['admitted']);self.assertEqual(ca['cal_seal']['temperature'],1.);self.assertEqual(r['cal_gate']['total'],76);self.assertEqual(r['held_gate']['total'],86);self.assertEqual(r['held_gate']['pairs']['28441'],1);self.assertFalse(r['held_gate']['admitted']);self.assertEqual(he['status'],'qualification_refusal');self.assertIsNone(r['temperature']);self.assertFalse(r['physical_authority']);self.assertFalse(r['causal_effect'])
if __name__=='__main__':unittest.main()
