from types import SimpleNamespace
from .opaque_byte_codec import build_codec

def test_ranked_opaque_roundtrip_and_recompose():
    enc=SimpleNamespace(vocab={'a':1,'b':2,'c':3,'ab':256,'bc':257,'abc':258},bpe_ranks={('a','b'):0,('b','c'):1,('ab','c'):2})
    c=build_codec(enc);assert c.expand((258,))==(1,2,3);assert c.collapse((1,2,3))==(258,);assert c.collapse((2,3))==(257,);assert c.collapse((2,1))==(2,1)
