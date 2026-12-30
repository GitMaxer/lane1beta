import unittest
from types import SimpleNamespace
import torch,numpy as np
from source_panel import Source
import crossed_panel as cross
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from onset_source import *
from run_g10b_native import source_design,ARMS,CUE
class TestOnset(unittest.TestCase):
    def make(self):
        rows=source_design();s=next(x for x,_,_,_ in rows if x.split=='train');h=next(x for x,_,_,_ in rows if x.split=='heldout'and source_key(x)==source_key(s));ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=8192,max_pos=64,seed=SEED+1405)
        q=torch.zeros(64);q[0]=1;ro.w_ca3_attractors=torch.stack([q,q]);ro.w_ca3_sdr=torch.zeros((2,2048));ro.w_ca3_salience=torch.ones(2);ro.register_episode_trace(0,[10,50256]);ro.register_episode_trace(1,[11,50256]);[ro._ensure_token_col(t)for t in (10,11,50256)]
        gate=SimpleNamespace(ro=ro,rows=[{source_key(s)},{('other',)}]);return s,h,ro,gate
    def test_inventory(self):
        ss=source_design();self.assertEqual(len(ss),16)
        for s,z,pair,g in ss:
            self.assertNotIn(cross.required_response(z.raw).encode(),s.raw)
            self.assertIn(g,(0,1,4,5))
        self.assertEqual(len(ARMS),5)
    def test_source_geometry(self):
        s,h,r,g=self.make();q=r.w_ca3_attractors[0]
        for mode in ('native','typed','rotated'):
            a=source_cue(s.raw,q,mode);b=source_cue(h.raw,q,mode);self.assertTrue(torch.equal(a,b));self.assertAlmostEqual(float(a.norm()),1,places=6)
            if mode!='native':self.assertAlmostEqual(math.acos(float(a@q)),ANGLE,places=6)
        self.assertFalse(torch.equal(source_cue(s.raw,q,'typed'),source_cue(s.raw,q,'rotated')))
    def test_authority_refusal(self):
        s,h,r,g=self.make();self.assertEqual(live_authority(r,g,s,0)[1],(10,50256))
        with self.assertRaises(RuntimeError):live_authority(r,g,s,1)
    def test_actual_native_writer_and_restore(self):
        s,h,r,g=self.make();img=ReplayBeforeImage(r);w=digest(r.w_swr_dend_out);shield=digest(r.shield.u_slow);rows=r.last_sparse_rows.clone()
        ev=[]
        for mode in ('native','typed','rotated'):
            d=replay_step(r,g,s,0,mode,ev.append,1);self.assertAlmostEqual(d,MATCH_DOSE,places=6);self.assertEqual(ev[-1]['target_from_live_trace'],10);self.assertEqual(ev[-1]['actual_trace'],[10,50256]);self.assertNotEqual(digest(r.w_swr_dend_out),w);img.restore();self.assertEqual(digest(r.w_swr_dend_out),w);self.assertEqual(digest(r.shield.u_slow),shield);self.assertTrue(torch.equal(r.last_sparse_rows,rows))
    def test_scope_complete_and_continuation(self):
        s,h,r,g=self.make();q=r.w_ca3_attractors[0]
        class Mini:
            def __init__(self):self.dendritic_plateau_readout=r
            def _language_apical_cue(self,ctx,pos):return q if pos==0 else torch.ones(64)
            def _language_score_context(self,tokens,scores,like):return like.clone()
        core=Mini();prov=SimpleNamespace(active_token=True,valid=lambda:0);ev=[]
        ctx=dict(pole_idx=0,trace_status='unique',trace=[10,50256])
        with OnsetScope(core,g,prov,s,'typed',ev.append).scope():
            a=core._language_apical_cue(ctx,0);d=r.apical_episode_code(a);sc=r.apical_logits(d,gate=12.);c=core._language_score_context(r.col_to_tok,sc,q)
            self.assertTrue(torch.equal(a,source_cue(s.raw,q,'typed')));self.assertTrue(torch.equal(core._language_apical_cue(ctx,1),torch.ones(64)))
        self.assertEqual([x['stage']for x in ev],['onset_cue','onset_code','onset_native_logits','onset_native_score_context','native_continuation_cue'])
if __name__=='__main__':torch.set_num_threads(1);torch.set_num_interop_threads(1);unittest.main(verbosity=2)
