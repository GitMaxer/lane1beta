from event_receipt import hash_event,valid_event,event_key
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER
import copy
vocab={i:''.join(_GPT2_BYTE_ENCODER[b] for b in txt) for i,txt in ((1,b' A'),(2,b' B'))}
def event(txt,ids,start):
    e=dict(text=txt,ids=ids,start=start,end=start+3,frames=[dict(tick=start+j,role=r,input_sha=str(j)) for j,r in enumerate(('source','motor','decoder','decoder'))],source_code=1,decoder_executed=True)
    e['seal']=hash_event(e);return e
def test_interval_adjacent():
    a,b=event('A',[1],4),event('B',[2],8)
    assert valid_event(a,vocab) and valid_event(b,vocab)
    assert event_key([a,b],12,vocab)==('A','B')
    assert event_key([event('B',[2],4),event('A',[1],8)],12,vocab)==('B','A')
def test_interval_gap_overlap_missing():
    a,b=event('A',[1],4),event('B',[2],8)
    assert event_key([a,b],13,vocab) is None
    assert event_key([a,event('B',[2],7)],11,vocab) is None
    assert event_key([a,event('B',[2],9)],13,vocab) is None
    assert event_key([b],12,vocab) is None
def test_drop_and_reseal_does_not_make_valid():
    a=event('A',[1],4);a['frames'].pop(2);a['seal']=hash_event(a)
    assert not valid_event(a,vocab)
def test_wrong_role_inside_interval():
    a=event('A',[1],4);a['frames'][2]['role']='external';a['seal']=hash_event(a)
    assert not valid_event(a,vocab)
def test_bytes_and_digest():
    a=event('A',[1],4);a['text']='B';a['seal']=hash_event(a)
    assert not valid_event(a,vocab)
    a=event('A',[1],4);a['frames'][1]['input_sha']='changed'
    assert not valid_event(a,vocab)
def test_no_decoder():
    a=event('A',[1],4);a['decoder_executed']=False;a['seal']=hash_event(a)
    assert not valid_event(a,vocab)
