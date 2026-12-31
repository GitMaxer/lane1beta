"""Recompute consequential native report outcomes from committed raw rows.

This is an archive consistency test, not a new native execution or training.
"""
import json
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parent.parent

def load(pkg,file):return json.loads((ROOT/pkg/file).read_text())
def exact(rows):return sum(r['actual']==r['target'] and r['eos'] for r in rows)

class NativeArchive(unittest.TestCase):
    def test_p332_p335_old_and_fresh_without_forcing(self):
        for pkg,file,counts,negative in [
            ('purple_vsa2_local_credit_gain_p332','adaptive-structured-eval-8.json',
             {'new':(8,8),'old':(6,6),'held':(8,8)},2),
            ('purple_vsa2_independent_online_p335','eval-5-wave6.json',
             {'new':(8,8),'old':(6,6),'held':(6,8),'fresh':(12,12),'oldfresh':(6,6)},4)]:
            data=load(pkg,file)
            self.assertEqual({k:(exact(v),len(v)) for k,v in data.items() if k!='negative'},counts)
            self.assertEqual(sum(not x['actual'] and x['eos'] for x in data['negative']),negative)
            self.assertEqual(len(data['negative']),negative)
            all_sources=[r['source']for v in data.values()for r in v]
            self.assertEqual(len(set(all_sources)),len(all_sources))
    def test_p336_controls(self):
        pkg='purple_vsa2_online_causal_ablation_p336'
        samples={}
        for arm,wanted in [('learned',8),('zero',0),('role_swap',4),('phase_swap',0)]:
            d=load(pkg,arm+'-rows.json')
            self.assertEqual((exact(d['held']),exact(d['old'])),(wanted,6))
            samples[arm]=tuple(r['source']for r in d['held'])
        self.assertEqual(len(set(samples.values())),1)
    def test_p346_exact_bits_target_and_learned_eos(self):
        pkg='purple_vsa2_four_axis_typed_transfer_p346';r=load(pkg,'SUMMARY.json')['result']
        idx={token:i for i,(_,token)in enumerate(r['labelwords'])}
        self.assertEqual(len(idx),16)
        rows=[x for f in ('typed-rows-0.json','typed-rows-1.json','typed-rows-2.json')for x in load(pkg,f)]
        fresh=[x for x in rows if x['group']=='fresh'];old=[x for x in rows if x['group']=='old'];negative=[x for x in rows if x['group']=='unqualified']
        self.assertEqual((exact(fresh),len(fresh),exact(old),len(old)),(32,32,6,6))
        self.assertEqual(len({x['source']for x in fresh}),32)
        for x in fresh:
            first=x['local_calls'][0];bits=first['bits']
            self.assertTrue(first['real_event'] and first['adapter_active'] and len(bits)==5 and bits[4]==1)
            self.assertEqual(sum(int(v)<<(3-i)for i,v in enumerate(bits[:4])),idx[x['target'][0]])
            self.assertEqual(x['finish'],'learned_eos')
        self.assertEqual(len(negative),6)
        self.assertTrue(all(not c['adapter_active']for x in old+negative for c in x['local_calls']))
        # Preserve, do not erase, the native baseline's unsupported emission.
        self.assertEqual(sum(bool(x['actual'])for x in negative),1)
    def test_strict_gate_and_donor_parity_receipt(self):
        p338=load('purple_vsa2_owner_bound_native_learning_p338','PARITY.json')
        self.assertEqual(p338['canonical_reproduced_sha'],p338['canonical_result_sha'])
        self.assertTrue(p338['complete_result_equal']);self.assertEqual(p338['physical_ticks'],689)
        self.assertFalse(load('purple_vsa2_physiology_rehearsal_p342','SUMMARY.json')['result']['gate'])

if __name__=='__main__':unittest.main()
