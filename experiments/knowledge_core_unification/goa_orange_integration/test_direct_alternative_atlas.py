from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,encode
from .direct_alternative_atlas import current_direct_alternatives

def fixture(witnesses=2):
    b=KnowledgeBody('explicit',('child','a','b'),{'rel':('child','parent')},min_groups=2)
    for k in ('a','b'):
      for j in range(witnesses):
        b.write(encode(dict(version=EVENT,origin='external',source=f'source:{k}:{j}',revision=0,group=f'fixture-group:{j}',event='edge:'+k,
            scope='s',context='c',time=1,predicate='rel',left='child',right=k,present=True,before={},after={},intervals={})))
    q=encode(dict(version=QUERY,scope='s',context='c',time=1,provenance='fixture',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate='rel',from_role='child',identity='child',to_role='parent',confidence=.9)]))
    return b,q

def test_actual_ambiguous_alternatives_single_source_and_revision():
    b,q=fixture();raw=b.dumps();a=current_direct_alternatives(b,namespace='explicit',packet=q)
    assert a.source_status=='ambiguous' and a.status=='current_explicit_alternatives' and tuple(x.identity for x in a.alternatives)==('a','b')
    assert a.source_calls==1 and a.event_checks==2 and all(x.groups==('fixture-group:0','fixture-group:1')for x in a.alternatives)and not a.execution_permitted and b.dumps()==raw
    assert current_direct_alternatives(b,namespace='explicit',packet=b' '+q+b' ')==a
    assert current_direct_alternatives(b,namespace='explicit',packet=q,max_events=1).status=='event_budget_refused'
    for pin in a.alternatives[0].pins:b.revoke(pin)
    fresh=current_direct_alternatives(b,namespace='explicit',packet=q)
    assert fresh.source_status=='observed' and fresh.model_sha!=a.model_sha and tuple(x.identity for x in fresh.alternatives)==('b',)
    assert current_direct_alternatives(b,namespace='foreign',packet=q).source_calls==0

def test_two_witness_policy_does_not_fake_corpus_independence():
    b,q=fixture(1);r=current_direct_alternatives(b,namespace='explicit',packet=q)
    assert r.source_status=='ambiguous' and r.status=='unqualified_explicit_event' and not r.alternatives
