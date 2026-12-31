from dataclasses import replace
import pytest
from .memory import *
def event(scope='material',role='temperature',alias='low',group='g0',revision=0,status='observed',canonical='cold',source='a'*64):return Evidence(scope,role,alias,group,revision,status,canonical,source)
def test_independent_lifecycle():
 m=Memory.initial();a=event();b=event(role='moisture',canonical='dry');m1=m.revise((a,b),expected=m.sha);assert m1.resolve(a.key,expected=m1.sha)==('observed','cold')
 c=event(group='g1',canonical='warm');m2=m1.revise((c,),expected=m1.sha);assert m2.resolve(a.key,expected=m2.sha)==('conflict',None) and m2.resolve(b.key,expected=m2.sha)==('observed','dry')
 m3=m2.revise((replace(c,revision=1,status='revoked',canonical=None),),expected=m2.sha);assert m3.resolve(a.key,expected=m3.sha)==('observed','cold') and m3.sha!=m1.sha
 m4=m3.revise((replace(a,revision=1,status='hypothesis',canonical='warm'),),expected=m3.sha);assert m4.resolve(a.key,expected=m4.sha)==('unknown',None)
 assert m1.resolve(a.key,expected=m4.sha)==('stale',None)
 assert m1.revise((a,),expected=m1.sha) is m1
 with pytest.raises(ValueError):m4.revise((a,),expected=m4.sha)
 with pytest.raises(ValueError):m1.revise((replace(a,revision=2),),expected=m1.sha)
 with pytest.raises(ValueError):m1.revise((replace(a,canonical='warm'),),expected=m1.sha)
 assert m1.resolve(b.key,expected=m1.sha)==('observed','dry')
def test_copy_on_write_and_atomic_reject():
 m=Memory.initial();a=event();n=m.revise((a,),expected=m.sha);assert sum(x is y for x,y in zip(m.shards,n.shards))==63
 with pytest.raises(ValueError):n.revise((event(group='g1'),replace(a,revision=3)),expected=n.sha)
 assert n.resolve(a.key,expected=n.sha)==('observed','cold')

def test_public_reconstruction_cannot_replace_bucket_under_retained_pin():
 a=event();m=Memory.initial();m=m.revise((a,),expected=m.sha)
 j=index(a.key);s=list(m.shards);old=s[j];b=old.buckets[0]
 s[j]=replace(old,buckets=(replace(b,canonical='warm'),))
 forged=replace(m,shards=tuple(s))
 assert forged.resolve(a.key,expected=m.sha)==('stale',None)
 with pytest.raises(ValueError):forged.revise((a,),expected=m.sha)
 assert m.resolve(a.key,expected=m.sha)==('observed','cold')
