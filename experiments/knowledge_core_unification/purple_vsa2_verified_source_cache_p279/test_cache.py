from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from .cache import SourceCache
from experiments.knowledge_core_unification.purple_vsa2_source_ingress_hkb_p276.ingress import issue
PIN='a'*64;OP='b'*64
split=lambda x:list(x);encode=lambda x:[ord(x)];project=lambda i:np.arange(64,dtype=np.float32)+i
def args(t):return dict(source_pin=sha256(t.encode()).hexdigest(),tokenizer_pin=PIN,operator_pin=OP,split=split,encode=encode,project=project)
def rec(t):
 ids=[ord(c) for c in ' '+t];kw=args(t);r,v=issue(t,ids,((1,2),(2,3)),**kw);return ids,kw|{'expected_view':r.view_sha},r,v
def test_exact_hit_tampering_and_eviction():
 c=SourceCache('owner',1);t='ab';ids,kw,r,v=rec(t);((a,s),hit)=c.read(r,t,ids,owner='owner',**kw);assert not hit and np.array_equal(a,v);((b,_),hit)=c.read(r,t,ids,owner='owner',**kw);assert hit and np.array_equal(b,v) and not b.flags.writeable
 with pytest.raises(ValueError):c.read(r,t,ids,owner='foreign',**kw)
 with pytest.raises(ValueError):c.read(r,t,[ids[0],ids[2],ids[1]],owner='owner',**kw)
 with pytest.raises(ValueError):c.read(r,'ac',ids,owner='owner',**kw)
 with pytest.raises(ValueError):c.read(r,t,ids,owner='owner',**(kw|{'operator_pin':'c'*64}))
 with pytest.raises(ValueError):c.read(r,t,ids,owner='owner',**(kw|{'expected_view':'c'*64}))
 e=c._entries[r];raw=(v+1).tobytes();c._entries[r]=replace(e,raw=raw,sha=sha256(raw).hexdigest())
 with pytest.raises(ValueError):c.read(r,t,ids,owner='owner',**kw)
 c.clear();c.read(r,t,ids,owner='owner',**kw);t2='cd';i2,k2,r2,_=rec(t2);c.read(r2,t2,i2,owner='owner',**k2);assert c.get(r,t,ids,owner='owner',**kw) is None
