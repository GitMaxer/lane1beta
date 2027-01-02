import numpy as np
from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_constraint_atlas import AnchorComparison,observed_intersection

def setup():
    names=('right','left','down','up','candidate','known')
    b=KnowledgeBody('constraint-fixture',(*names,*(f'src:{n}'for n in names)),{'loc':('observer','object')})
    pts=((.65,.38),(.55,.38),(0.,-.1),(0.,.1),(0.,0.),(.3,0.))
    refs=[]
    for k,(x,y)in zip(names,pts,strict=True):
        # Second observed facet ensures an otherwise unknown first facet
        # can have an observed source frame and current identity.
        keep=(1,)if k=='candidate'else (0,1);coord=np.array([[x,y],[0.,0.]])
        for g in range(2):
            b.write(witness('target',f'src:{k}',k,coord[list(keep)].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
        p=packet('target',f'src:{k}');f=b.read(p);refs.append(FacetRequest(f.anchor,f.identity,p))
    spec=RegionSpec('target','scope','target',1,LABELS[:2],tuple(r.packet for r in refs))
    groups=(AnchorComparison(refs[0],refs[1]),AnchorComparison(refs[2],refs[3]))
    return b,spec,tuple(refs),groups

def test_actual_current_anchor_intersection_joint_certificate():
    b,spec,r,g=setup();ns=b._owner.namespace;before=b.dumps()
    a=observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:])
    for mode in ('pair','dual'):
        c=observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:],mode=mode)
        assert a.source_calls==c.source_calls==6 and a.recipe_sha==c.recipe_sha
        assert a.rows[0].state==0 and c.rows[0].state==-1 and c.rows[1].state==-1
        assert c.rows[0].decisions[0].certified_lower>0 and not c.execution_permitted and c.scope_complete
        assert c.rows[0].source.frame_sha==a.rows[0].source.frame_sha
        assert b.dumps()==before
    cap=observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:],mode='pair',max_pair_checks=0)
    assert cap.rows[0].state==0 and cap.pair_checks==0 and cap.source_calls==6

def test_actual_exclusion_source_refusal_and_budget():
    b,spec,r,g=setup();ns=b._owner.namespace
    # Redundant positive halfspace covers the full product simplex; the
    # jointly impossible exclusion is definitively outside all completions.
    broad=(AnchorComparison(r[0],r[1],slack=10.),)
    q=observed_intersection(b,namespace=ns,spec=spec,positive=broad,exclusions=(g,),candidates=r[4:],mode='pair')
    assert q.rows[0].state==1 and q.source_calls==6 # repeated exact anchors read once
    assert observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:],max_reads=5).source_calls==0
    f=b.read(r[4].packet);b.revoke(f.pins[0]);y=observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:],mode='pair')
    assert y.status=='partial_scope'and y.rows[0].state is None and not y.scope_complete
    f=b.read(r[0].packet);b.revoke(f.pins[0]);a=observed_intersection(b,namespace=ns,spec=spec,positive=g,candidates=r[4:],mode='pair')
    assert a.status=='unqualified_constraint_anchor'and a.source_calls==1 and not a.rows
    assert observed_intersection(b,namespace='foreign',spec=spec,positive=g,candidates=r[4:]).source_calls==0

def test_canonical_alias_not_duplicate_anchor_witness():
    b,spec,r,g=setup();ns=b._owner.namespace
    broad=(AnchorComparison(r[0],r[1],slack=10.),)
    a=observed_intersection(b,namespace=ns,spec=spec,positive=broad,exclusions=(g,),candidates=r[4:],mode='pair')
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    gg=(replace(g[0],near=alias),g[1])
    c=observed_intersection(b,namespace=ns,spec=spec,positive=broad,exclusions=(gg,),candidates=r[4:],mode='pair')
    assert a==c and len(c.anchors)==4 and c.source_calls==6
