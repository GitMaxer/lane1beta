import numpy as np
import pytest
from .test_context_product_atlas import product_world
from .context_product_atlas import rank_context_product
from .test_overlap_fusion import fusion_world
from .overlap_product_atlas import OverlapFactor,rank_overlap_product
from .compact_product_atlas import compact_product,restore_product,naive_product

def test_full_and_partial_product_wire_exact_diagnostic():
    b,f,h,q=product_world(nh=18);s=np.array([[1.,0.],[0.,1.],[.3,.7]])
    r=rank_context_product(b,f,h,q[:3],s);w=compact_product(r)
    assert restore_product(w)==r and len(w)<len(naive_product(r))and not restore_product(w).execution_permitted
    with pytest.raises(ValueError):restore_product(w.replace(b'candidate_only',b'candidate_bogus',1))
    b,sp,a,m,h,y=fusion_world();f=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(m));q=m[0].validation_anchors[:3]
    r=rank_overlap_product(b,f,h,q,s,share_current_reads=True)
    assert restore_product(compact_product(r))==r and all(v.unknown_rank==2 for z in restore_product(compact_product(r)).results for x in z.candidates for v in x.factors)
    b.revoke(a.region('a').point(h[0]).pins[0])
    r=rank_overlap_product(b,f,h,q,s,share_current_reads=True)
    assert restore_product(compact_product(r))==r

def test_envelope_checksum_is_not_authority_and_counters_are_validated():
    import json
    from hashlib import sha256
    from .compact_atlas import _encode
    b,f,h,q=product_world(nh=12);r=rank_context_product(b,f,h,q[:1],np.array([[1.,0.]]));w=compact_product(r)
    for field,value in (('execution_permitted',True),('calls',r.hkb_calls+1)):
        env=json.loads(w);env['payload'][field]=value;env['sha256']=sha256(_encode(env['payload'])).hexdigest()
        with pytest.raises(ValueError):restore_product(_encode(env))
