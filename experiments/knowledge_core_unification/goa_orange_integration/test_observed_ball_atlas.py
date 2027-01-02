import numpy as np
from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_ball_atlas import AnchorBall,observed_ball_intersection

def setup():
    names=('a','b','c','q','partial','known')
    body=KnowledgeBody('ball-fixture',(*names,*(f'src:{n}'for n in names)),{'loc':('observer','object')})
    vertices=.96*np.eye(3)+.04/3
    coords=np.stack((vertices[0],vertices[1],vertices[2],np.ones(3)/3,np.ones(3)/3,vertices[0]))
    refs=[]
    for i,k in enumerate(names):
        point=np.array([coords[i],np.ones(3)/3])@_SIMPLEX;keep=np.array([1])if k=='partial'else np.arange(2)
        for g in range(2):
            body.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
        p=packet('target',f'src:{k}');f=body.read(p);refs.append(FacetRequest(f.anchor,f.identity,p))
    spec=RegionSpec('target','scope','target',1,LABELS[:2],tuple(r.packet for r in refs))
    return body,spec,tuple(refs)

def test_actual_pair_and_three_ball_current_proofs():
    b,z,r=setup();ns=b._owner.namespace;before=b.dumps()
    balls=(AnchorBall(r[0],.2),AnchorBall(r[1],.2))
    a=observed_ball_intersection(b,namespace=ns,spec=z,positive=balls,candidates=r[4:])
    c=observed_ball_intersection(b,namespace=ns,spec=z,positive=balls,candidates=r[4:],mode='pair')
    assert a.rows[0].state==0 and c.rows[0].state==-1 and c.rows[0].decisions[0].certified_lower>0
    assert a.source_calls==c.source_calls==4 and a.recipe_sha==c.recipe_sha and a.anchors==c.anchors and b.dumps()==before
    triple=tuple(AnchorBall(k,.50)for k in r[:3])
    p=observed_ball_intersection(b,namespace=ns,spec=z,positive=triple,candidates=r[4:],mode='pair')
    d=observed_ball_intersection(b,namespace=ns,spec=z,positive=triple,candidates=r[4:],mode='dual')
    assert p.rows[0].state==0 and d.rows[0].state==-1 and p.source_calls==d.source_calls==5

def test_observed_radius_alias_revocation_and_caps():
    b,z,r=setup();ns=b._owner.namespace
    measured=AnchorBall(r[0],radius_from=r[3],slack=.01)
    a=observed_ball_intersection(b,namespace=ns,spec=z,positive=(measured,),candidates=r[4:])
    explicit=AnchorBall(r[0],radius2=a.radii2[0][0])
    c=observed_ball_intersection(b,namespace=ns,spec=z,positive=(explicit,),candidates=r[4:])
    assert a.rows==c.rows and a.source_calls==4 and c.source_calls==3
    alias=replace(r[0],packet=b' '+r[0].packet+b' ')
    broad=(AnchorBall(r[0],3.),);exc=(AnchorBall(r[0],.2),AnchorBall(r[1],.2))
    aa=observed_ball_intersection(b,namespace=ns,spec=z,positive=broad,exclusions=(exc,),candidates=r[4:],mode='pair')
    cc=observed_ball_intersection(b,namespace=ns,spec=z,positive=broad,exclusions=((replace(exc[0],center=alias),exc[1]),),candidates=r[4:],mode='pair')
    assert aa==cc and aa.rows[0].state==1 and aa.source_calls==4
    cap=observed_ball_intersection(b,namespace=ns,spec=z,positive=broad,exclusions=(exc,),candidates=r[4:],mode='pair',max_pair_checks=0)
    assert cap.rows[0].state==0 and cap.source_calls==4 and cap.pair_checks==0
    assert observed_ball_intersection(b,namespace=ns,spec=z,positive=(measured,),candidates=r[4:],max_reads=3).source_calls==0
    f=b.read(r[3].packet);b.revoke(f.pins[0]);y=observed_ball_intersection(b,namespace=ns,spec=z,positive=(measured,),candidates=r[4:])
    assert y.status=='unqualified_ball_anchor' and y.source_calls==2 and not y.rows
