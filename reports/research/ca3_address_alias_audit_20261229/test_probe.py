"""Lightweight independent controls and immutable receipt consistency checks.
Native full inventory/context probes are separate, not replayed by unit tests.
"""
import collections,json,math,unittest
from pathlib import Path
from probe import analytic_bins, native_bins, group_summary, FIXED, N, M, PIN, ASSET_HASH
HERE=Path(__file__).resolve().parent

class AddressAuditTests(unittest.TestCase):
 def test_actual_native_hash_modulo_and_order(self):
    from ziwago.cognition.language.parts.readout_math import ReadoutMath
    import torch
    for a,b in FIXED:
        self.assertEqual(native_bins(a),native_bins(b));self.assertEqual(native_bins(a),analytic_bins(a))
        self.assertNotEqual(native_bins(a),native_bins(b+1))
        self.assertTrue(torch.equal(ReadoutMath.compute_cortical_sdr2048([a,b],False),ReadoutMath.compute_cortical_sdr2048([b,a],False)))
 def test_full_distinct_groups_formula(self):
    m=collections.defaultdict(list)
    for t in range(N):m[analytic_bins(t)].append(t)
    self.assertEqual(len(m),M);self.assertEqual(collections.Counter(map(len,m.values())),{24:943,25:1105})
    self.assertEqual(sum(len(x)*(len(x)-1)//2 for x in m.values()),591768)
    for t in (-1,True,1.1):
        with self.assertRaises(ValueError):analytic_bins(t)
 def test_inventory_receipt(self):
    r=json.loads((HERE/'receipt.json').read_text());self.assertEqual(r['tested_source'],PIN);self.assertEqual(r['assets_sha256'],ASSET_HASH)
    self.assertEqual(r['mathematical_formula_match'],N);self.assertEqual(r['ca3_hash']['distinct'],M);self.assertEqual(r['ca3_hash']['unordered_alias_pairs'],591768)
    for k in ('vsa_binary','projection_numeric_equal','projection_byte_equal'):
        self.assertEqual(r[k]['distinct'],N);self.assertEqual(r[k]['unordered_alias_pairs'],0)
    self.assertEqual(r['unresolved_ids'],[50256]);self.assertEqual(r['direct_projection_sample_count'],60)
    self.assertEqual(r['alias_cosine']['n'],591768);self.assertEqual(r['shifted_nonalias_control_cosine']['n'],591768)
    self.assertLess(r['alias_cosine']['max'],.985);self.assertEqual(r['alias_cosine']['cos_ge_0.985'],0)
    self.assertEqual(len(r['component_trials']),20)
    self.assertTrue(all(x['distinct_written_poles'] and x['both_resolve_own_written_pole'] for x in r['component_trials']))
 def test_context_receipt_and_distinctness_not_own_retrieval(self):
    r=json.loads((HERE/'context_receipt.json').read_text());self.assertEqual(r['tested_source'],PIN);self.assertEqual(r['assets_sha256'],ASSET_HASH)
    self.assertEqual(r['actual_physical_ticks'],0);self.assertFalse(r['full_flat_learning']);self.assertEqual(len(r['results']),48)
    seen=set();merged=[]
    for x in r['results']:
        key=(x['scope'],tuple(x['ids']),x['prefix_len']);self.assertNotIn(key,seen);seen.add(key)
        n=x['prefix_len'];a,b=x['prompt_ids'];self.assertEqual(a[:n],b[:n]);self.assertEqual(len(a),n+1);self.assertNotEqual(a[-1],b[-1])
        self.assertTrue(math.isfinite(x['q_cosine']));self.assertFalse(x['q_bytes_equal'])
        self.assertEqual(x['sdr_equal'],x['scope']=='alias')
        if not x['distinct_written_poles']:
            self.assertGreaterEqual(x['q_cosine'],.985);self.assertEqual(x['trace_final'],['ambiguous']);self.assertFalse(x['distinct_retrieved_poles']);merged.append(key)
        else:
            self.assertLess(x['q_cosine'],.985);self.assertEqual(x['trace_final'],['unique','unique']);self.assertTrue(x['distinct_retrieved_poles'])
        self.assertTrue(x['both_resolve_own_written_pole']) # not sufficient for distinct identities if both write same pole
    self.assertEqual(merged,[('alias',(2266,4314),16),('shifted_nonalias',(2266,4315),16)])

if __name__=='__main__':unittest.main(verbosity=2)
