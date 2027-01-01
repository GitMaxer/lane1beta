import unittest,os
import torch
from native_flat_scope import t_sha
from source_alignment_fork import select
from source_alignment_prep import AlignmentPrep
from test_real_source_bank_scope import RealSourceBank
class Alignment(unittest.TestCase):
 def test_geometry_only_choice_and_incomplete_event_refusal(self):
    g=torch.Generator().manual_seed(18501);ref={};groups={};candidates={i:{}for i in range(4)}
    for j in range(4):
     s=f'train-{j}';v=torch.randn(516,generator=g);ref[s]=dict(feature=v.tolist(),feature_sha=t_sha(v),eventful=True);groups[s]=('ctx',str(j//2))
     for i in range(4):
      d=abs(i-(j//2+1));x=v+d*.1; candidates[i][s]=dict(feature=x.tolist(),feature_sha=t_sha(x),eventful=True,qualified=True,correct=i==0)
    choice,_=select(ref,candidates,groups);self.assertEqual(choice,{('ctx','0'):1,('ctx','1'):2})
    candidates[2]['train-3']['eventful']=False;choice,_=select(ref,candidates,groups);self.assertEqual(choice[('ctx','1')],1)
 @unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
 def test_actual_real_source_physical_prelude_sham_and_revoked(self):
    for mode,revoke in [('cue',False),('sham',False),('cue',True)]:
        helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();s,p,chosen=helper.selected(c,b,q,cue,ctx);key=q.key+(q.context.literal,q.operation)
        a=AlignmentPrep(c,b,{key:2},mode);tick=c.chemistry.tick;before=c.life.training_active
        try:
            with a.scope(),b.scope(q.source_id)as call:
                s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen
                if revoke:b.query_registry.revoke(cue.occurrence_id)
                c._prepare_language_sequence(chosen)
            self.assertEqual(a.rows[0]['dose'],0 if revoke else 2);self.assertEqual(c.chemistry.tick-tick,6 if revoke else 8);self.assertEqual(c.life.training_active,before)
            if not revoke:
                self.assertAlmostEqual(a.rows[0]['stimulus_norm'],float(chosen.norm()),places=6)
                if mode=='cue':self.assertAlmostEqual(a.rows[0]['selected_cue_cosine'],1.,places=5)
        finally:s.close();b.fact_registry.close()
