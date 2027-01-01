from dataclasses import replace
import numpy as np,pytest
from experiments.knowledge_core_unification.orange_spatial_atlas.learned_phase_chart import LearnedPhaseChart,PhaseObservation

def chart():
    support=[(i%19,)for i in range(32)]
    model=dict(support=support,frequency_values=[[.7]]*32,weights=[1/32]*32,mu=[0.]*19,sd=[1.]*19)
    return LearnedPhaseChart.from_model('a'*64,'b'*64,'test',1,model)
def test_chart_wire_local_revision_and_tamper():
    c=chart();assert LearnedPhaseChart.parse(c.wire())==c
    x=np.arange(19,dtype=np.float32)/10
    a=PhaseObservation.from_values('id',0,'a'*64,x);p=c.encode(a)
    x[1]+=1;b=PhaseObservation.from_values('id',1,'a'*64,x);q,affected=c.revise(p,a,b)
    assert c.verify(q,b) and affected==(1,20)
    keep=np.ones(64,bool)
    for k in affected:keep[2*k:2*k+2]=False
    assert p.values[keep].tobytes()==q.values[keep].tobytes()
    with pytest.raises(ValueError):c.verify(p,b)
    with pytest.raises(ValueError):c.revise(p,a,replace(b,epoch=2))
    with pytest.raises(ValueError):c.encode(replace(a,source_pin='c'*64))
    with pytest.raises(ValueError):LearnedPhaseChart.parse(c.wire()+b'\0')
