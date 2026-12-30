import types,unittest
from unittest.mock import patch
import torch
import full_wave_physical as f
class Life:
    def tick(self,owner,x):
        owner.chemistry.tick+=1
        z=types.SimpleNamespace(tick_id=owner.chemistry.tick,active_zone_ids=[0],zone_weights=torch.ones(1),spikes_by_zone=torch.ones((1,2)),mesh_activity=torch.ones(2),mesh_winner_zones=torch.ones(1),mesh_final_source=torch.ones(1),router_input=torch.ones(2))
        return types.SimpleNamespace(zone_event_frames=(z,))
class Owner:
    def __init__(self):self.life=Life();self.chemistry=types.SimpleNamespace(tick=0)
    def _require_life(self):return self.life
    def _prepare_language_query(self,prompt,q,*a,**kw):
        for _ in range(2):self.life.tick(self,q)
        return q
    def _language_token_components(self,q,prefix,pos,*a,**kw):
        for _ in range(4):self.life.tick(self,q)
        return q

def fake_train(core,Flat,rows,Pair,wave,mode,atlas,all_sources,emit,nr,guard):
    start=core.chemistry.tick
    for x in rows:
        q=core._prepare_language_query(x['prompt'],torch.ones(64))
        core._language_token_components(q,[],0)
        core._language_token_components(q,x['response_ids'],1)
    return dict(physical_ticks=core.chemistry.tick-start)
class Physical(unittest.TestCase):
    def test_exact_20_ticks_and_hook_rollback(self):
        core=Owner();rows=[dict(prompt='x',key='x',response_ids=[10]),dict(prompt='y',key='y',response_ids=[20])];receipts=[]
        with patch.object(f,'ORIGINAL_TRAIN',fake_train):
            d=f.train_wave(core,None,rows,None,1,'stock',None,None,receipts.append,None,lambda:None)
        self.assertEqual(d['physical_ticks'],20); self.assertEqual(len(receipts),21)
        self.assertEqual([x['tick']for x in receipts[:-1]],list(range(1,21)))
        self.assertEqual(receipts[-1]['phase_counts'],dict(PREP=4,ONSET=8,STOP=8));self.assertEqual(receipts[-1]['spike_count_proxy'],40)
        self.assertEqual([x['prefix']for x in receipts[16:20]],[[20]]*4)
        self.assertNotIn('_prepare_language_query',vars(core));self.assertNotIn('_language_token_components',vars(core));self.assertNotIn('tick',vars(core.life))
    def test_wrong_actual_prefix_fails_and_restores_hooks(self):
        core=Owner();rows=[dict(prompt='x',key='x',response_ids=[10])]
        def wrong(core,*a):
            q=core._prepare_language_query('x',torch.ones(64));core._language_token_components(q,[11],1)
        with patch.object(f,'ORIGINAL_TRAIN',wrong):
            with self.assertRaises(RuntimeError):f.train_wave(core,None,rows,None,1,'stock',None,None,lambda x:None,None,lambda:None)
        self.assertNotIn('_prepare_language_query',vars(core));self.assertNotIn('_language_token_components',vars(core));self.assertNotIn('tick',vars(core.life))
if __name__=='__main__':unittest.main(verbosity=2)
