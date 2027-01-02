import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set

def test_actual_current_third_groups_cold_source_revision():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.01,))
    cal=calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[12:],mode='rank')
    assert cal.status=='candidate_set_calibration_only' and len(cal.proof.calibration.groups)==9 and cal.source_calls==144
    v=project_current_contrastive_set(b,proof=cal.proof,query=x[0],candidates=y[:4],query_group=18)
    assert v.status=='candidate_set_only' and 1<=len(v.candidates)<=4 and v.source_calls==149 and not v.exchangeability_verified and not v.factual_match_verified and not v.execution_permitted
    assert project_current_contrastive_set(KnowledgeBody.loads(raw),proof=cal.proof,query=x[0],candidates=y[:4],query_group=18)==v and b.dumps()==raw
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert project_current_contrastive_set(b,proof=cal.proof,query=x[0],candidates=y[:4],query_group=18).status=='stale_or_unqualified_residual'

def test_insufficient_groups_full_set_and_exact_read_cap():
    b,s,F,C,x,y,p=fixture(groups=13)
    a=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,))
    cal=calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[12:],mode='normalized_gap')
    assert cal.status=='insufficient_groups_full_set' and cal.proof.calibration.threshold is None and cal.source_calls==88
    v=project_current_contrastive_set(b,proof=cal.proof,query=x[0],candidates=y[:4],query_group=11)
    assert v.status=='insufficient_groups_full_set' and v.candidates==tuple(r.anchor for r in y[:4]) and v.source_calls==93
    assert project_current_contrastive_set(b,proof=cal.proof,query=x[0],candidates=y[:4],query_group=11,max_reads=92).source_calls==0
    with pytest.raises(ValueError):project_current_contrastive_set(b,proof=cal.proof,query=x[0],candidates=y[:4],query_group=10)
    with pytest.raises(ValueError):calibrate_current_contrastive_set(b,orientation=a.proof,residual=C[:8])
