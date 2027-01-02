"""Portable detached wire-schema controls and optional exact Yellow fixture."""
from types import SimpleNamespace
from hashlib import sha256
import os
import pytest
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external
from experiments.knowledge_core_unification.hkb.superposition import _probe
from .audit import audit_explicit,refuse_target_generation
from .witness import load_yellow,run_pair


def test_detached_explicit_schema_remains_unbound_even_on_exact_current_rows():
    # These are detached caller schema stand-ins, not live Yellow authority.
    snap=SimpleNamespace(owner='yellow-schema',generation='v',context='ctx',scope_version='s')
    fact=lambda i,subject,pred,obj:SimpleNamespace(id=i,subject=subject,predicate=pred,object=obj,context='ctx',source='group-'+i,version='v',polarity=1,status='observation',functional=True,scope_version='s')
    supp=(fact('a','x','p','y'),fact('b','y','q','z'));guard=(fact('g','x','guard','w'),);rows={f.id:f for f in supp+guard};calls=[]
    req=SimpleNamespace(snapshot=snap,status='derived',proof_key=sha256(b'declared wire proof only').hexdigest(),support=supp,guards=guard)
    def direct(i):calls.append(i);return rows.get(i)
    _,m,_,_,_,q,_=setup_external(28461);packet=_probe(q.address).wire();kwargs=dict(get_snapshot=lambda:snap,get_fact=direct,memory=m,qualified=q,packet=packet)
    r=audit_explicit(req,**kwargs)
    assert tuple(calls)==('a','b','g')*2 and r.yellow.direct_row_checks==6
    assert not r.yellow.proof_replayed and not r.source_identity_joined and not r.native_authority and not r.execution_permitted and not r.request_generation_permitted
    assert r.orange.pins==q.pins and r.status=='unbound_cross_authority'
    with pytest.raises(ValueError):refuse_target_generation(r)
    wrong=list(q.address);wrong[4],wrong[6]=wrong[6],wrong[4]
    with pytest.raises(ValueError):audit_explicit(req,**(kwargs|dict(packet=_probe(tuple(wrong)).wire())))
    wrong_snap=SimpleNamespace(**(vars(snap)|dict(scope_version='other')))
    with pytest.raises(ValueError):audit_explicit(req,**(kwargs|dict(get_snapshot=lambda:wrong_snap)))
    rows['a']=SimpleNamespace(**(vars(rows['a'])|dict(source='changed')))
    with pytest.raises(ValueError):audit_explicit(req,**kwargs)


def test_actual_pinned_yellow_request_and_lookup_only_fixture():
    path=os.environ.get('N16_YELLOW_SOURCE')
    if not path:pytest.skip('external pinned Yellow source files not vendored into Orange')
    y,f=load_yellow(path)
    r=run_pair(y,f,28461)
    assert r['yellow_graph_lookup_count']==0 and len(r['refusals'])==10
    assert r['direct']['status']==r['derived']['status']==r['same_value_revision']['status']=='unbound_cross_authority'
    assert r['direct']['orange']['pins']!=r['same_value_revision']['orange']['pins']
    assert r['direct']['yellow']==r['same_value_revision']['yellow']
