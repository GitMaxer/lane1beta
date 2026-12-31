from types import MappingProxyType
from .opaque_byte_codec import ByteCodec
from .single_token_leaf_operator import SingleTokenLeafOperator

def test_domain_refusal_not_counted_as_correct_and_no_fallback():
    # all known prefix+new pairs are tokens except the k=29 query.
    ranks={(i,8):(i,256+i)for i in list(range(10,18))+list(range(20,25))+list(range(30,35))+[50]};c=ByteCodec(MappingProxyType({v:(a,b)for(a,b),(_,v)in ranks.items()}),MappingProxyType(ranks),'fixture');f=[((i,7),(i,8))for i in range(10,18)];cal=[((i,7),(i,8))for i in range(20,25)];p=[((i,7),(i,8))for i in range(30,35)]
    op=SingleTokenLeafOperator(c,f,cal,p);assert op.predict((50,7))==(50,8);assert op.predict((29,7))is None
