from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,encode
from .dependency_group_guard import guard_current_dependencies,verify_dependency_guard

def fixture():
    b=KnowledgeBody('explicit',('child','a'),{'rel':('child','parent')})
    for j in range(2):
        b.write(encode(dict(version=EVENT,origin='external',source=f's:{j}',revision=0,group=f'g:{j}',event='edge',
            scope='s',context='c',time=1,predicate='rel',left='child',right='a',present=True,before={},after={},intervals={})))
    q=encode(dict(version=QUERY,scope='s',context='c',time=1,provenance='fixture',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate='rel',from_role='child',identity='child',to_role='parent',confidence=.9)]))
    return b,q

def test_dependency_collapse_cannot_upgrade_source():
    b,q=fixture();raw=b.dumps();kw=dict(namespace='explicit',packet=q)
    a=guard_current_dependencies(b,**kw,dependency_map=(('g:0','same'),('g:1','same')))
    assert a.source_status=='observed' and a.status=='dependent_support_refused' and a.declared_clusters==('same',)
    d=guard_current_dependencies(b,**kw,dependency_map=(('g:0','first'),('g:1','second')))
    assert d.status=='declared_support_boundary_only' and not d.execution_permitted and not d.source_authenticated
    assert a.binding_sha!=d.binding_sha and b.dumps()==raw
    m=guard_current_dependencies(b,**kw,dependency_map=(('g:0','first'),))
    assert m.status=='dependency_mapping_incomplete'
    assert verify_dependency_guard(b,receipt=a,**kw,dependency_map=(('g:0','same'),('g:1','same')))==a
    b.revoke(b.read(q).pins[0])
    x=guard_current_dependencies(b,**kw,dependency_map=(('g:0','first'),('g:1','second')))
    assert x.status=='source_insufficient_evidence' and x.source_status=='insufficient_evidence'
    assert verify_dependency_guard(b,receipt=a,**kw,dependency_map=(('g:0','same'),('g:1','same')))is None
