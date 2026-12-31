from dataclasses import replace
from hashlib import sha256
from .memory import ObservedMemory
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import make_plan
PIN='a'*64
split=lambda x:list(x)
enc=lambda x:[ord(x)]
def ids(x):return [ord(c) for c in (' '+x.strip() if x.strip() else '')]
def mem():return ObservedMemory('owner',PIN,split,enc,())
def test_dedup_revocation_and_staleness():
 m=mem();p=make_plan('ab',PIN,split,enc,ids('ab'));assert m.observe('ab',ids('ab'),p);a=m.view();assert m.has_observation(p.input_digest,p.digest);assert not m.observe('ab',ids('ab'));assert a==m.view();assert m.observe('ac',ids('ac'));b=m.view();assert not m.recognizes(a);assert b.weight(b'b')>b.weight(b'a');assert b.weight(b'z')==1;assert m.revoke(sha256(b'ac').hexdigest());assert m.view().frequencies==a.frequencies;assert m.has_observation(p.input_digest,p.digest)
def test_forgery_and_foreign_view():
 import pytest
 m=mem();p=make_plan('ab',PIN,split,enc,ids('ab'));with_bad=replace(p,tokenizer_pin='b'*64)
 with pytest.raises(ValueError):m.observe('ab',ids('ab'),with_bad)
 assert m.view().count==0;assert not m.recognizes(replace(m.view(),owner='other'));assert not m.revoke('missing')
