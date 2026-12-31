from dataclasses import replace
from .plan import make_plan,verify
PIN='a'*64
split=lambda x:list(x)
encode=lambda x:[ord(x)]
def plan(x):return make_plan(x,PIN,split,encode,[ord(c) for c in (' '+x.strip() if x.strip() else '')])
def test_coverage_and_exact_identity():
 p=plan('猫 é!');assert b''.join(s.raw for s in p.spans)==p.canonical;assert all(a.end==b.begin for a,b in zip(p.spans,p.spans[1:]));assert p.digest!=plan('猫 e\u0301!').digest;assert p.input_digest!=plan(' 猫 é! ').input_digest
 assert plan('  ').ids==()
def test_attestation_rebuild():
 x='a!';p=plan(x);v=lambda q:verify(q,x,PIN,split,encode,p.ids)
 assert v(p);assert not v(replace(p,spans=tuple(reversed(p.spans))));assert not v(replace(p,digest='b'*64));assert not v(replace(p,tokenizer_pin='b'*64));assert not v(replace(p,spans=(replace(p.spans[0],end=9),)+p.spans[1:]));assert not verify(p,x,PIN,split,encode,p.ids[:-1])
def test_reject_invalid_ids():
 import pytest
 with pytest.raises(ValueError):make_plan('a',PIN,split,encode,[True,97])
