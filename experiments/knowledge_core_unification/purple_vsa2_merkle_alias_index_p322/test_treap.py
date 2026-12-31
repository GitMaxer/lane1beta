from dataclasses import replace
import random,pytest
from .treap import Memory
from experiments.knowledge_core_unification.purple_vsa2_alias_evidence_lifecycle_p318.memory import Memory as Sharded,Evidence,digest
def test_same_content_deterministic_order_and_equivalence():
 x=[Evidence('scope','role','a'+str(i),'source',0,'observed','v'+str(i%3),digest([i]))for i in range(1000)]
 a=Memory.initial();b=Sharded.initial();am=a.revise(x,expected=a.sha);bm=b.revise(x,expected=b.sha);rev=a.revise(reversed(x),expected=a.sha);assert am.sha==rev.sha
 rng=random.Random(322);latest={r.key:r for r in x}
 for j in range(500):
  k=rng.choice(x).key;r=latest[k];status=('observed','hypothesis','revoked')[j%3];e=replace(r,revision=r.revision+1,status=status,canonical=None if status=='revoked'else 'v'+str(j%3),source=digest([j,'new']));latest[k]=e
  am=am.revise((e,),expected=am.sha);bm=bm.revise((e,),expected=bm.sha)
 assert all(am.resolve(r.key,expected=am.sha)==bm.resolve(r.key,expected=bm.sha)for r in x)
 assert am.resolve(x[0].key,expected=a.sha)==('stale',None)
 with pytest.raises(ValueError):am.revise((x[0],),expected=a.sha)

def test_public_reconstruction_cannot_issue_alias_under_retained_pin():
 # Public dataclass reconstruction is not an acquisition event. Before this
 # guard, a caller could replace a root bucket's canonical output while keeping
 # the same previously published generation and node hashes.
 a=Memory.initial();x=Evidence('scope','role','fog','group',0,'observed','old',digest(['source']))
 m=a.revise((x,),expected=a.sha)
 forged=replace(m,root=replace(m.root,bucket=replace(m.root.bucket,canonical='new')))
 assert forged.resolve(x.key,expected=m.sha)==('stale',None)
 with pytest.raises(ValueError):forged.revise((x,),expected=m.sha)
 # Same expected pin never authorizes freshly rehashed externally supplied nodes.
 assert replace(m,sha=m.sha).resolve(x.key,expected=m.sha)==('stale',None)
 assert m.resolve(x.key,expected=m.sha)==('observed','old')
