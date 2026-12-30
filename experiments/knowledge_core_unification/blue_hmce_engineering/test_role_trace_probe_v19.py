"""Actual native CA3 writer/cue/code on isolated fixture, not Flat native efficacy."""
import sys,unittest,types
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=HERE.parent
sys.path[:0]=[str(BASE/'blue_hmce_relation_gate'),str(BASE/'blue_hmce_native'),str(BASE/'next_native'),str(ROOT.parent/'lane1-ask-wave7-hidden-prep')]
from source_panel import Source
from source_hidden import parse,source_key,literal
import torch
from relation_gate import Gate,ReadoutBanks
from test_gate import begin,end
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from role_trace_probe_v19 import *
class Mini:
    _language_apical_cue=Flat._language_apical_cue
    _transmit_temporal_vector=Flat._transmit_temporal_vector
    temporal_mode='bypass'
    def __init__(self):
        self.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=19);self.chemistry=types.SimpleNamespace(tick=0);self.spiking_language_loop=types.SimpleNamespace(last_features=None,decoder_input=lambda x:x)
    def get_vec64(self,t):return torch.ones(64)*int(t)
    def _language_token_components(self,q,prefix,pos,*a,**kw):
        cue=self._language_apical_cue(self.ctx,pos);c=self.dendritic_plateau_readout.apical_episode_code(cue);x=self._transmit_temporal_vector(torch.nn.functional.normalize(q+c,dim=0));self._last_mesh_context=dict(ca3_pole_idx=self.ctx['pole_idx'],ca3_trace_status='unique',ca3_cue_available=True,ca3_swr_status='fixture_actual_code')
        self.chemistry.tick+=1;self.spiking_language_loop.last_features=x;return None,types.SimpleNamespace(presented_input=x,zone_event_frames=[types.SimpleNamespace(tick_id=self.chemistry.tick)])

def sources():
    out=[]
    for pair in (('Ethan','Rachel'),('Simon','Maya')):
        for a,b in (pair,pair[::-1]):
            for role in ROLE:out.append(Source(f'{a}-{b}-{role}',0,f'Dawn file: {a} sent a parcel to {b}. Give the {role} badge.'.encode(),'train','B',0))
    out.append(Source('held',0,b'Night file: Simon received a parcel from Ethan. Identify the sender badge.','heldout','B',1))
    out.append(Source('unknown',0,b'Dawn file: Oliver sent a parcel to Ethan. Give the sender badge.','negative','N',0))
    return out
class T(unittest.TestCase):
    def make(self,reverse=False):
        c=Mini();ss=sources();logs=[];g=Gate(c,ss,'keyed',logs.append,key_fn=source_key,parse_fn=literal)
        train=ss[:8];gen=torch.Generator().manual_seed(7);qs=[torch.nn.functional.normalize(torch.randn(64,generator=gen),dim=0)for _ in train]
        with g.scope([s.source_id for s in train]):
            for s in train:begin(g,s,True);end(g,s)
            for i,q in enumerate(qs):
                label=20+(7-i if reverse else i);row=ReadoutBanks._imprint_ca3_pole(c.dendritic_plateau_readout,q,[1,2],[label],1.);c.dendritic_plateau_readout.register_episode_trace(row,[label,50256])
        bank=RoleBank(c,g,ss,parse,logs,logs,fixture=True);return c,ss,g,logs,bank
    def test_exact_native_train_rows_opposite_role_and_label_blind_geometry(self):
        c,ss,g,logs,b=self.make();d,tt,gg,ll,bb=self.make(True)
        for s,t in zip(ss[:8],tt[:8]):
            x,y,z=b.refs_for(s);xx,yy,zz=bb.refs_for(t)
            self.assertEqual(x.key[2],y.key[2]);self.assertNotEqual(x.key[1],y.key[1]);self.assertEqual(x.key[1],z.key[1]);self.assertNotEqual(x.key[2],z.key[2]);self.assertEqual(b.rows[y.key].partner_ref,z.key[2])
            for mode in MODES:
                v,m=contrast(*(c.dendritic_plateau_readout.w_ca3_attractors[r.row]for r in (x,y,z)),mode)
                w,n=contrast(*(d.dendritic_plateau_readout.w_ca3_attractors[r.row]for r in (xx,yy,zz)),mode)
                self.assertTrue(torch.equal(v,w));self.assertEqual(m,n)
    def test_scoped_actual_native_first_cue_and_code_no_continuation_edit(self):
        for mode in MODES:
            c,ss,g,logs,b=self.make();s=ss[8];own,opp,non=b.refs_for(s);geo=[dict(stage='prepared_native_cue',source=s.source_id,selected_row=own.row),dict(stage='actual_apical_context',row=own.row,status='unique',reason='native_selected_source_row')];out=[];p=RoleProbe(b,s,mode,geo,out.append);c.ctx=dict(pole_idx=own.row,trace_status='unique',trace=[20,50256]);q=torch.ones(64)/8
            with g.scope(),p.scope():
                _,one=c._language_token_components(q,[],0)
                # Stock continuation is exact native trace token-code return.
                self.assertTrue(torch.equal(c._language_apical_cue(c.ctx,1),c.get_vec64(20)))
            self.assertEqual(len(p.calls),1);r=p.calls[0];self.assertTrue(r['actual_code_consumed']);self.assertEqual(r['cue']['actual_return']['sha256'],r['code']['input']['sha256']);self.assertEqual(r['cue']['context_row'],own.row);self.assertEqual(r['presented']['sha256'],r['transmit']['output']['sha256']);self.assertFalse(r['teacher_injected']);self.assertNotIn('_language_apical_cue',vars(c));b.verify()
            if mode=='own':self.assertEqual(r['cue']['original'],r['cue']['actual_return'])
            else:self.assertAlmostEqual(r['cue']['angle'],ANGLE,places=6)
    def test_independent_physical_pin_and_full_vocab_join_fixture(self):
        c,ss,g,logs,b=self.make();s=ss[0];own,opp,non=b.refs_for(s);geo=[dict(stage='prepared_native_cue',source=s.source_id,selected_row=own.row),dict(stage='actual_apical_context',row=own.row,status='unique',reason='native_selected_source_row')];p=RoleProbe(b,s,'opposite_role_same_ref',geo,lambda r:None);c.ctx=dict(pole_idx=own.row,trace_status='unique',trace=[20,50256])
        with g.scope(),p.scope():c._language_token_components(torch.ones(64)/8,[],0)
        t=p.calls[0];scores=np.zeros(50257,dtype='<f4');scores[222]=1
        e=[dict(stage='physical',prep=False,position=0,tick=t['native_frames'][0],input=t['transmit']['output']),dict(stage='decoder_component',pos=0,read=t['read'])]
        ranks=[dict(position=0,eventful=True,winner=222,feature_sha256=t['read']['sha256'],score_f32_sha256=sha(scores.tobytes()),score_f32_b64=base64.b64encode(scores.tobytes()).decode())]
        z=join_physical(p,e,ranks,native_feature_hash=lambda a:sha(a.tobytes()));self.assertTrue(z['physical_pin_exact']);self.assertEqual(z['winner'],222)
        e[0]['input']=dict(t['transmit']['output'],sha256=sha(b'wrong'))
        with self.assertRaises(RuntimeError):join_physical(p,e,ranks,native_feature_hash=lambda a:sha(a.tobytes()))
    def test_unknown_foreign_stale_and_wrong_context_refuse(self):
        c,ss,g,logs,b=self.make();s=ss[0];own,opp,non=b.refs_for(s)
        with self.assertRaises(RuntimeError):b.refs_for(ss[-1])
        with self.assertRaises(RuntimeError):b.refs_for(Source(s.source_id,0,s.raw,'train','B',0))
        c.ctx=dict(pole_idx=opp.row,trace_status='unique',trace=[20,50256]);geo=[dict(stage='prepared_native_cue',source=s.source_id,selected_row=own.row),dict(stage='actual_apical_context',reason='native_selected_source_row',row=own.row,status='unique')]
        with self.assertRaises(RuntimeError):
            with g.scope(),RoleProbe(b,s,'own',geo,lambda r:None).scope():c._language_token_components(torch.ones(64)/8,[],0)
        c.dendritic_plateau_readout.w_ca3_attractors[own.row,0]+=1
        with self.assertRaises(RuntimeError):b.verify()
if __name__=='__main__':unittest.main()
