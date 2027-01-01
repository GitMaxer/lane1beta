"""Actual detached native episode provenance mechanics, synthetic external proof."""
import unittest
from test_outer_hippo_retention import owner,item
from native_dht_source_witness import stored_witness
from native_flat_scope import t_sha
class Witness(unittest.TestCase):
    def test_exact_native_source_key_and_query(self):
        h=owner(cap=8);a,k=item(11);p=k['language_payload'];p['key']='10:12:-1:11:0'
        p['learning_receipt']=dict(target_position=1,target_token_id=0,prefix_ids=[11],loss_status='scored',loss=.1)
        proof=dict(source_bpe=[10,12],selected_sha=t_sha(p['query'].detach().float().flatten()),source_id='observed')
        before=h.vsa_dht.next_ep_id;self.assertTrue(h.store_episode(*a,**k))
        r=stored_witness(h,before,proof);self.assertEqual(r['status'],'witnessed_historical_write');self.assertFalse(r['retention_permission'])
        for bad in (None,{**proof,'source_bpe':[12,10]},{**proof,'selected_sha':'wrong'}):
            with self.assertRaises(RuntimeError):stored_witness(h,before,bad)
        with self.assertRaises(RuntimeError):stored_witness(h,before+1,proof)
