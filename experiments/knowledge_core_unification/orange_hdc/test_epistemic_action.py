import unittest,os
from pathlib import Path
from types import SimpleNamespace
import torch
import panel as rp
from native_epistemic_map import NativeEpistemicMAP
from native_context_map import atom
from test_native_rehearsal_component import ActualCapture
from test_wave35_historical_dendritic_credit import sha
from epistemic_action import from_source_status,teacher_word
from epistemic_panel import expand
from bpe_input import BPECodec
class Action(unittest.TestCase):
 def test_distinct_actual_native_full_vocabulary_action_stamps(self):
    for status,action in [('unknown_identity','ask_identity'),('ambiguous_context','choose_context')]:
        m,out,l=ActualCapture().fixture();c=SimpleNamespace(spiking_language_loop=l,encode_text=lambda x:[1,2])
        q=SimpleNamespace(prompt='negative observed',source_status=status);call=SimpleNamespace(source_id='neg-x',preparation=[{'bound':False,'actual_source_ids':[1,2]}])
        b=SimpleNamespace(core=c,active=call,declared={'neg-x':q});a=NativeEpistemicMAP(c,b,'epistemic_action')
        with a.scope():
            scores=l.predict(out,l.token_ids);mask=atom(516,'epistemic-source-action',action).to(l.last_features)
            self.assertTrue(torch.equal(scores,(l.last_features*mask)@l.w_projector))
            self.assertEqual(a.summary['neg-x']['epistemic_action'],action)
            if status=='unknown_identity':
                r=l.learn(out,102,l.token_ids);self.assertTrue(r['updated'])
            else:
                q.source_status='unknown_context';W=l.w_projector.clone();root=sha(m)
                with self.assertRaises(RuntimeError):l.learn(out,102,l.token_ids)
                self.assertTrue(torch.equal(W,l.w_projector));self.assertEqual(root,sha(m))
 def test_actual_declared_source_targets_absent_and_one_bpe(self):
    if not os.environ.get('ORANGE_BPE_ASSETS'):self.skipTest('actual BPE assets')
    c=BPECodec(Path(os.environ['ORANGE_BPE_ASSETS']));q=expand(rp.source_panel);truth=rp.teacher_inventory(q,rp.observed_facts());words=set()
    for x in q:
     if x.split in('negative','negative_train','negative_held')and x.operation=='partner':
        word=teacher_word(x,truth[x.source_id]['status']);ids=c.tokens(word.encode())[0];src=c.tokens(x.raw)[0];self.assertEqual(len(ids),1);self.assertNotIn(ids[0],src);self.assertNotIn(word.encode(),x.raw);words.add(word)
    self.assertEqual(words,{'identity','location','choose','verify','evidence'})
