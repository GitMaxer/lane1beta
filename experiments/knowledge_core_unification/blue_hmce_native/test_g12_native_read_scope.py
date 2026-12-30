"""Component tests, one actual native predict method on synthetic read.
No native Flat/MoE owner, training, source generation or efficacy claim.
"""
import math,unittest,types
import numpy as np
import torch
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
from g12_read_bridge import Observation
import g12_native_read_scope as g

OWNER='a'*64;Q=np.zeros(64,np.float32);Q[0]=1

def read(i):
    z=np.zeros(516,np.float32);z[i]=z[64+i]=z[128+i]=z[384+i]=1;z[512:]=[.001,.002,.003,.004];return z

def ob(raw,rd,row=2,event=True,owner=OWNER):return Observation(raw,owner,row,Q,rd,event)
def pair(raw,i,which):return g.PairedTrainingRead(which,ob(raw,read(i),owner='prior'),ob(raw,read(i)))

def provider(o):
    out={};theta=.1;x=o.read
    for name,i in zip(('candidate','angle_sham','deranged'),(20,21,22)):
        y=x.copy()
        for a,b in g.BLOCKS[:3]:
            v=x[a:b];u=np.zeros(len(v),np.float32);u[i]=1;assert float(v@u)==0
            y[a:b]=math.cos(theta)*v+math.sin(theta)*u
        out[name]=y
    return out,'admitted_detached'

class TestScope(unittest.TestCase):
    def setUp(self):
        self.ledger=g.PhysicalNovelty((pair(b'fit',0,'fit'),pair(b'cal',1,'cal')))
        self.roster=g.FrozenSourceRoster(tuple(g.SourcePlan(x,c)for x,c in ((b'fit','fit'),(b'cal','cal'),(b'held','held'),(b'alias-control','known_alias_control'),(b'unknown','safety'))))
        self.auth=g.RowAuthority(OWNER,'b'*64,'c'*64,{2:{'known'},3:{'foreign'},4:{'known','foreign'}})
        self.key=lambda raw:None if raw==b'unknown' else'known'
    def dec(self,raw,mode='candidate',propose=provider):return g.ReadDecision(self.roster,raw,OWNER,self.key,self.auth,self.ledger,mode,propose)
    def test_exact_physical_alias_refused(self):
        o=ob(b'held',read(0));called=[];z,r=self.dec(b'held',propose=lambda o:called.append(1)).decide(o)
        self.assertEqual(r['status'],'held_physical_alias_exact_stock');self.assertFalse(r['held_physical_eligible']);self.assertFalse(called);self.assertTrue(np.array_equal(z,o.read))
        self.assertFalse(r['physical_novelty']['read_new']);self.assertTrue(r['physical_novelty']['raw_new'])
    def test_same_row_query_novel_read_allowed(self):
        o=ob(b'held',read(2));z,r=self.dec(b'held').decide(o)
        self.assertTrue(r['physical_novelty']['physical_novel']);self.assertFalse(r['physical_novelty']['q_row_new']);self.assertTrue(r['held_physical_eligible']);self.assertFalse(np.array_equal(z,o.read));self.assertTrue(np.array_equal(z[384:],o.read[384:]))
    def test_alias_mechanical_only(self):
        z,r=self.dec(b'alias-control').decide(ob(b'alias-control',read(0)));self.assertTrue(r['known_alias_mechanical_only']);self.assertFalse(r['held_physical_eligible'])
        z,r=self.dec(b'alias-control').decide(ob(b'alias-control',read(2)));self.assertEqual(r['status'],'alias_control_not_alias_exact_stock')
    def test_foreign_source_event_and_safety(self):
        for raw,row,event in ((b'held',3,True),(b'held',4,True),(b'held',-1,True),(b'held',2,False),(b'unknown',2,True),(b'fit',2,True)):
            o=ob(raw,read(2),row,event);z,r=self.dec(raw).decide(o);self.assertTrue(np.array_equal(z,o.read));self.assertFalse(r['held_physical_eligible'])
    def test_no_unplanned_or_cross_owner(self):
        with self.assertRaises(RuntimeError):self.dec(b'not-rostered')
        with self.assertRaises(RuntimeError):self.dec(b'held').decide(ob(b'held',read(2),owner='foreign'))
    def test_fit_cal_raw_and_actual_anchor_gate(self):
        with self.assertRaises(RuntimeError):g.PhysicalNovelty((pair(b'fit',0,'fit'),pair(b'fit',1,'cal')))
        with self.assertRaises(RuntimeError):g.PairedTrainingRead('fit',ob(b'fit',read(0)),ob(b'fit',read(0),3))
    def test_bad_control_refuses_not_unmatched_score(self):
        def bad(o):
            p,status=provider(o);p['angle_sham']=o.read.copy();return p,status
        with self.assertRaises(RuntimeError):self.dec(b'held',propose=bad).decide(ob(b'held',read(2)))
    def test_writer_receipt_authority_chain_component(self):
        # Synthetic component receipts, not an organism learning trial.
        ro=types.SimpleNamespace(w_ca3_attractors=torch.from_numpy(Q.copy()).reshape(1,64),w_ca3_sdr=torch.zeros((1,2048)),w_ca3_salience=torch.ones(1),sdr_column_usage=torch.ones(2048));core=types.SimpleNamespace(dendritic_plateau_readout=ro)
        rel=dict(stage='relation_write',source='s',raw_sha=g.hash_bytes(b'fit'),source_key=repr('known'),route_key=repr('known'),row=0,new=True,query_sha=g.sha(Q),side_before=g.source_rows_sha([]),side_after=g.source_rows_sha([{'known'}]),bank_before='a'*64,bank_after=g.native_bank_sha(ro))
        native=dict(stage='ca3_write',key='s',n_before=0,n_after=1,selected=0,q=g.array_receipt(Q),pole_after=g.array_receipt(Q))
        auth=g.RowAuthority.from_actual_writes(core,OWNER,{'s':b'fit'},self.key,[(rel,native)]);self.assertTrue(auth.actual_write_receipts_verified);self.assertEqual(auth.verified_write_count,1);self.assertTrue(auth.admits(0,'known'));self.assertFalse(self.auth.actual_write_receipts_verified)
        for r,n in [(dict(rel,route_key=repr('foreign')),native),(rel,dict(native,selected=1)),(dict(rel,bank_after='0'*64),native)]:
            with self.assertRaises(RuntimeError):g.RowAuthority.from_actual_writes(core,OWNER,{'s':b'fit'},self.key,[(r,n)])

    def test_real_native_predict_component_no_owner(self):
        # Actual source method and full W shape, synthetic isolated features.
        torch.set_num_threads(1);loop=CoincidenceLanguageLoop.__new__(CoincidenceLanguageLoop)
        loop.architecture_id=g.NATIVE_ARCH;loop.d_features=516;loop.mode='normal';loop.learning_enabled=False;loop.token_ids=list(range(g.VOCAB));loop.last_features=torch.zeros(516);loop.collect_telemetry=False;loop.last_spike_nonzero=True;loop.w_projector=torch.zeros((516,g.VOCAB),dtype=torch.float32)
        loop.w_projector[2,0]=1;loop.w_projector[20,1]=20;native=torch.from_numpy(read(2));loop.cortical_features=lambda out,mode:native.clone();out=types.SimpleNamespace();history=loop.last_features.clone();Wsha=g.t_sha(loop.w_projector);events=[];native_predict=loop.predict.__func__
        ordinary=loop.predict(out,loop.token_ids);self.assertEqual(int(ordinary.argmax()),0)
        dec=self.dec(b'held');mk=lambda r,e:ob(b'held',r,event=e)
        with g.projector_scope(loop,dec,mk,events.append):scores=loop.predict(out,loop.token_ids)
        self.assertEqual(int(scores.argmax()),1);self.assertEqual(len(events),1);self.assertEqual(events[0]['full_vocab'],50257);self.assertTrue(events[0]['native_read_committed_unchanged']);self.assertTrue(torch.equal(loop.last_features,native));self.assertTrue(torch.equal(loop.last_features[64:128],native[64:128]));self.assertEqual(g.t_sha(loop.w_projector),Wsha);self.assertIs(loop.predict.__func__,native_predict);self.assertNotIn('decoder_input',vars(loop));require_quiescent_prediction_credit(loop,'component test')
        # Actual native stock/alias uses the exact ordinary projector result.
        alias_dec=self.dec(b'held');loop.cortical_features=lambda out,mode:torch.from_numpy(read(0));before=loop.predict(out,loop.token_ids)
        with g.projector_scope(loop,alias_dec,mk,events.append):after=loop.predict(out,loop.token_ids)
        self.assertTrue(torch.equal(before,after));self.assertEqual(events[-1]['status'],'held_physical_alias_exact_stock')
        # Hooks restored even on forbidden sparse output attempt, no score.
        with self.assertRaises(RuntimeError):
            with g.projector_scope(loop,dec,mk,events.append):loop.predict(out,[0,1])
        self.assertIs(loop.predict.__func__,native_predict);self.assertNotIn('decoder_input',vars(loop));self.assertEqual(g.t_sha(loop.w_projector),Wsha)

if __name__=='__main__':unittest.main()
