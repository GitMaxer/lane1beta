from template_audit import template,induce,query,audit

def r(s,f):return {'source':s,'declared_frame':f}

def test_template_minimum_independent_sets():
    a=r('Boris is followed by Ada',('follow','Ada','Boris'));b=r('Daryl is followed by Cora',('follow','Cora','Daryl'))
    assert query('Lee is followed by Mira',induce([a])) is None
    assert query('Lee is followed by Mira',induce([a,b]))==('follow','Mira','Lee')
    assert query('Lee is not followed by Mira',induce([a,b])) is None
    assert query('Lee is followed by Lee',induce([a,b])) is None

def test_identical_literals_opposite_role_assignment_conflict():
    a=r('relation=follow|participants=Ada,Boris',('follow','Ada','Boris'));b=r(a['source'],('follow','Boris','Ada'));c=r('relation=follow|participants=Cora,Daryl',('follow','Cora','Daryl'))
    q=induce([a,b,c]);assert q[0]['status']=='conflicting_observed_role_assignment'
    assert query('relation=follow|participants=Lee,Mira',q) is None

def test_duplicate_occurrence_not_template():
    assert template('Ada sees Boris beside Ada',('see','Ada','Boris')) is None
    assert template('Ada sees Ada',('see','Ada','Ada')) is None

def test_holdout_entire_pair():
    a=r('Ada follows Boris',('follow','Ada','Boris'));b=r('Boris follows Ada',('follow','Boris','Ada'));c=r('Cora follows Daryl',('follow','Cora','Daryl'))
    z=audit({'owners':[a,b,c]});assert z['heldout_deferred']==3 and z['heldout_wrong']==0
