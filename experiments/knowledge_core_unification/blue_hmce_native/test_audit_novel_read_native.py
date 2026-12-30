"""Synthetic auditor fixtures only, never native result evidence."""
import base64,copy,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import audit_novel_read_native as a
import g12_native_read_scope as ns
from audit_g12_conflict_fork import Bank,row_digest
import novel_read_source as src

P=Path(__file__).with_name('G12N_SOURCE_PROTOCOL.json');PROTOCOL=json.loads(P.read_text())

def start():return dict(stage='start',seed=src.SEED,source_rows=PROTOCOL['source_rows'],source_protocol_sha=hashlib.sha256(P.read_bytes()).hexdigest())

def run_rows(rows):
    with tempfile.TemporaryDirectory()as d:
        p=Path(d)/'fixture.jsonl';p.write_text(''.join(json.dumps(r)+'\n'for r in rows));return a.run(p)

class TestAudit(unittest.TestCase):
    def test_partial_never_synthesized(self):
        x=run_rows([start()]);self.assertEqual(x['status'],'PARTIAL_OR_FAIL');self.assertFalse(x['native_terminal']);self.assertEqual(x['actual_free_probes'],0)
        x=run_rows([start(),dict(stage='terminal',status='FAIL')]);self.assertEqual(x['status'],'PARTIAL_OR_FAIL');self.assertTrue(x['native_terminal'])
    def test_fake_terminal_rejected(self):
        with self.assertRaises(RuntimeError):run_rows([start(),dict(stage='terminal',status='COMPLETE_DIAGNOSTIC')])
    def test_wrong_protocol_rejected(self):
        x=start();x['source_protocol_sha']='0'*64
        with self.assertRaises(RuntimeError):run_rows([x])
    def test_actual_synthetic_receipt_verification_and_tamper(self):
        c=next(x for x in PROTOCOL['source_rows']if x['cohort']=='safety');q=np.ones(64,np.float32)/8;rd=np.zeros(516,np.float32);sc=np.zeros(50257,np.float32);qrec=ns.array_receipt(q);rrec=ns.array_receipt(rd);scores=ns.array_receipt(sc);bank=Bank();w='c'*64
        z=dict(stage='native_read_bridge_pos0',source_sha=c['raw_sha'],source_key=repr(src.route(c['prompt'].encode())),row=-1,q_sha=qrec['sha256'],native_read_sha=rrec['sha256'],native_features_sha=rrec['sha256'],used_read_sha=rrec['sha256'],history_sha=ns.sha(rd[64:128]),actual_selected_q=qrec,actual_native_read=rrec,actual_used_read=rrec,eventful=False,full_vocab=50257,W_sha=w,native_read_committed_unchanged=True,no_teacher_credit=True,score_sha=scores['sha256'],status='observe_only')
        p=dict(stage='panel',tag='synthetic_fixture',mode='observe',key=c['key'],bridge=[dict(stage='native_read_bridge_prepare',prompt_ids=c['prompt_ids'],verified_unique_native_row=-1),z,dict(stage='native_read_bridge_scope_complete',W_sha=w)],events=[dict(stage='selected_query',q=qrec,indices=[-1]),dict(stage='physical',tick=1),dict(stage='decoder_component',pos=0,read=rrec)],ranks=[dict(eventful=False,full_vocabulary_count=50257,score_f32_sha256=scores['sha256'],score_f32_b64=scores['b64'],native_linear_max_abs_error=None)],expected=None,exact=None,actual=dict(decision_ids=[50256],learned_eos=False,eventless_decisions=1,physical_ticks=1),W_after=w,provenance_after=row_digest(bank.rows),clock_after=0)
        self.assertEqual(a.check_panel(p,c,bank)['status'],'observe_only')
        bad=copy.deepcopy(p);bad['bridge'][1]['source_sha']='0'*64
        with self.assertRaises(RuntimeError):a.check_panel(bad,c,bank)
        bad=copy.deepcopy(p);bad['bridge'][1]['used_read_sha']='0'*64
        with self.assertRaises(RuntimeError):a.check_panel(bad,c,bank)

if __name__=='__main__':unittest.main()
