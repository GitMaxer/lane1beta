from pathlib import Path
from types import SimpleNamespace
import pytest,torch
from probe import core,thash
from layout import view,verify,raw,exact,ordered_layout,pieces
from fixtures import PAIRS,PLAIN
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
@pytest.fixture(scope='module')
def c():return core(SimpleNamespace(assets=Path(__file__).resolve().parents[1]/'lane-web-r2-assets'),113)
@pytest.mark.parametrize('i',range(len(PAIRS)))
def test_exact_contrast_and_roundtrip(c,i):
 _,a,b=PAIRS[i];x,y=view(c,a),view(c,b)
 for source,r in ((a,x),(b,y)):assert verify(c,source,r) and raw(c._id_to_token_raw,r['ids'])==b' '+source.encode()
 assert x['ids']!=y['ids'] and x['source_sha']!=y['source_sha']
@pytest.mark.parametrize('i',[0,1,2,3,5,8,13,16,19])
def test_layout_resegmentation(c,i):
 _,a,_=PAIRS[i];x=view(c,a);ids=x['ids'];v,_,_=_worker_bpe_state()
 alt=[v[_GPT2_BYTE_ENCODER[b]] for b in raw(c._id_to_token_raw,ids)]
 n=c.compute_stimulus_vec64(c.encode_text(a));p,notes=ordered_layout(c,ids,n);q,other=ordered_layout(c,alt,n)
 assert thash(p)==thash(q) and notes==other
def test_layout_positions():
 text='  ledger\r\n\tvalue ';r=pieces(text)
 assert r==[('space',' '),('space',' '),('lexical','ledger'),('space','\r\n'),('space','\t'),('lexical','value'),('space',' ')]
def test_plain_coordinate_when_unpadded(c):
 assert view(c,'ledger value')['ids']==c.encode_text('ledger value')
def test_not_reconstructing_missing_whitespace(c):
 a='    ledger value';r=view(c,a)
 assert r['stock_ids']==c.encode_text(a.strip())!=r['ids']
def test_tampering(c):
 t='  ledger';r=view(c,t);r['source_hex']='00';assert not verify(c,t,r)
@pytest.mark.parametrize('source',['',' ','\t','\n\u00a0'])
def test_empty_invalid(c,source):
 with pytest.raises(ValueError):view(c,source)
def test_special_invalid(c):
 with pytest.raises(ValueError):raw(c._id_to_token_raw,[50256])
