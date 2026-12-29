from test_layout import c
from layout import view,raw,ordered_layout
from detail import detail_residual
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from probe import thash
def test_plain_no_events(c):
 t='reading mark';r=view(c,t);n=c.compute_stimulus_vec64(c.encode_text(t))
 a,_=ordered_layout(c,r['ids'],n);b,rep=detail_residual(c,r['ids'],n)
 assert thash(a)==thash(b) and rep['events']==0
def test_duplicate_whitespace_count(c):
 a,b='reading  mark','reading   mark';n=c.compute_stimulus_vec64(c.encode_text(a))
 p,r=detail_residual(c,view(c,a)['ids'],n);q,s=detail_residual(c,view(c,b)['ids'],n)
 assert r['events']==s['events']==1 and thash(p)!=thash(q)
def test_segmentation_parity(c):
 t='  reading\r\n\tmark ';r=view(c,t);n=c.compute_stimulus_vec64(c.encode_text(t));v,_,_=_worker_bpe_state()
 alt=[v[_GPT2_BYTE_ENCODER[x]] for x in raw(c._id_to_token_raw,r['ids'])]
 a,ar=detail_residual(c,r['ids'],n);b,br=detail_residual(c,alt,n)
 assert thash(a)==thash(b) and ar==br
def test_position_difference(c):
 a,b='reading  mark value','reading mark  value';n=c.compute_stimulus_vec64(c.encode_text(a))
 p,_=detail_residual(c,view(c,a)['ids'],n);q,_=detail_residual(c,view(c,b)['ids'],n)
 assert thash(p)!=thash(q)
