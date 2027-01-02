from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,encode,decode
from .reported_variant_atlas import current_reported_variants

def fixture(negative=False):
    b=KnowledgeBody('explicit',('child','a','b'),{'rel':('child','parent')})
    for j,k in enumerate(('a','b')):
        b.write(encode(dict(version=EVENT,origin='external',source=f's:{j}',revision=0,group='dependency',event='edge',
            scope='s',context='c',time=1,predicate='rel',left='child',right=k,present=not(negative and j==1),before={},after={},intervals={})))
    q=encode(dict(version=QUERY,scope='s',context='c',time=1,provenance='fixture',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate='rel',from_role='child',identity='child',to_role='parent',confidence=.9)]))
    return b,q

def test_conflicting_variants_and_revisions_preserve_polarity():
    b,q=fixture(True);raw=b.dumps();kw=dict(namespace='explicit',packet=q,dependency_map=(('dependency','shared'),))
    a=current_reported_variants(b,**kw)
    assert a.source_status=='conflict' and a.status=='current_reported_variants_only' and len(a.variants)==2
    assert {x.right for x in a.variants}=={'a','b'} and {x.polarity for x in a.variants}=={True,False}
    assert all(x.status=='reported_conflicting_variant'and x.matches_query and x.declared_clusters==('shared',)and not x.execution_permitted for x in a.variants)
    assert a.source_calls==1 and a.event_checks==1 and not a.source_authenticated and not a.execution_permitted and b.dumps()==raw
    assert current_reported_variants(b,**dict(kw,packet=b' '+q+b' '))==a
    assert current_reported_variants(b,**kw,max_variants=1).status=='variant_budget_refused'
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['source']=='s:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    x=current_reported_variants(b,**kw);assert x.binding_sha!=a.binding_sha
    b.revoke(x.variants[0].pins[0]);y=current_reported_variants(b,**kw)
    assert y.source_status=='insufficient_evidence' and len(y.variants)==1 and y.variants[0].status=='reported_insufficient_variant'

def test_explicit_reported_variant_in_different_context_not_silently_removed():
    b=KnowledgeBody('explicit',('child','a','b'),{'rel':('child','parent')})
    for j,k in enumerate(('a','b')):
        b.write(encode(dict(version=EVENT,origin='external',source=f's:{j}',revision=0,group='dependency',event='edge',
            scope='s',context=f'c{j}',time=1,predicate='rel',left='child',right=k,present=True,before={},after={},intervals={})))
    q=encode(dict(version=QUERY,scope='s',context='c0',time=1,provenance='fixture',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate='rel',from_role='child',identity='child',to_role='parent',confidence=.9)]))
    x=current_reported_variants(b,namespace='explicit',packet=q)
    assert x.source_status=='conflict' and len(x.variants)==2 and sum(v.matches_query for v in x.variants)==1
