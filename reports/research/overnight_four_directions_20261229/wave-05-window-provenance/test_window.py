import copy
import pytest
from byte_window import raw,safe_past,cue,certify,occurrence
from stream import PastWindow
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER
VOC={i:_GPT2_BYTE_ENCODER[i] for i in range(256)}
def test_utf8_split_stream():
 b='A猫🐱B'.encode();p=PastWindow()
 for i in range(1,len(b)+1):
  assert p.advance(VOC,[b[i-1]])==safe_past(VOC,list(b[:i]),1)
def test_incomplete_prefix_defers_never_invents_character():
 b='猫'.encode()
 s,r=safe_past(VOC,list(b[:2]),1)
 assert s=='' and r['pending_hex']==b[:2].hex()
 assert cue('prompt',VOC,list(b[:2]),1)[0]=='prompt'
 s,r=safe_past(VOC,list(b),1);assert s=='猫' and r['left_expanded']==2
def test_literal_replacement_not_removed():
 s,r=safe_past(VOC,list('�'.encode()),3);assert s=='�'
def test_transaction_reject_invalid_utf8():
 p=PastWindow();p.advance(VOC,[0xe7]);before=(p.length,p.pending,p._hash.hexdigest())
 with pytest.raises(UnicodeDecodeError):p.advance(VOC,[0x20])
 assert (p.length,p.pending,p._hash.hexdigest())==before
def test_invalid_or_eos():
 with pytest.raises(ValueError):raw(VOC,[50256])
 with pytest.raises(ValueError):safe_past(VOC,[True],1)
def test_corpus_identity_separate():
 assert occurrence('a'*64,42,b'abc',0)!=occurrence('b'*64,42,b'abc',0)
def fixture(accepted=True):
 r={'target_position':0,'target_token_id':7,'prefix_ids':[],'pair_id':'p','event_id':'e','window_offset':2,'event_position':2}
 s=dict(tick=6,onset_hashes=['a'],receipt=r,accepted=accepted,before=1,after=2 if accepted else 1)
 if accepted:s.update(eid=1,stored_hashes=['a'],stored_receipt=r,native_address_verified=True)
 return dict(event=dict(event_id='e',window_offset=2),before=0,after=6,query=dict(before=0,after=2,hashes=['a']),credits=[dict(before=2,after=6,frames=[3,4,5,6],receipt=r)],stores=[s],report_receipts=[r])
def test_occurrence_certificate_reject_unowned_or_gap():
 a=fixture();assert certify(a,[7]);a['credits'][0]['before']=3
 assert not certify(a,[7])
def test_duplicate_is_observation_not_owner():
 a=fixture(False);assert certify(a,[7]);a['stores'][0]['eid']=999
 assert not certify(a,[7])
def test_tamper_terminal_store_address():
 a=fixture();a['stores'][0]['stored_hashes']=['other'];assert not certify(a,[7])
def test_wrong_target_or_frame():
 a=fixture();assert not certify(a,[8]);a['credits'][0]['frames']=[3,5,6];assert not certify(a,[7])
def test_wrong_event_id_not_accepted():
 a=fixture();a['event']['event_id']='other';assert not certify(a,[7])
def test_malformed_fails_closed():
 assert not certify({},[7])
