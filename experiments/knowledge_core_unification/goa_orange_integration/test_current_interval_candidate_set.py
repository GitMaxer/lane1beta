import pytest
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .current_interval_candidate_set import lift_current_interval_set

def test_actual_current_lift_exact_cold_and_read_cap():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.01,)).proof
    c=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union').proof
    args=dict(proof=c,query=x[0],candidates=y[:4],query_group=18)
    exact=project_current_contrastive_set(b,**args,engine='union')
    z=lift_current_interval_set(b,**args,depths=((3,3),)*4)
    assert set(z.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(z.possible)
    assert z.source_calls==221 and not z.factual_match_verified and not z.exchangeability_verified
    e=lift_current_interval_set(b,**args,depths=((0,0),)*4,exact_anchors=tuple(r.anchor for r in y[:4]))
    assert e.exact_numeric_set and e.possible==exact.candidates
    assert lift_current_interval_set(KnowledgeBody.loads(raw),**args,depths=((3,3),)*4)==z
    assert lift_current_interval_set(b,**args,depths=((3,3),)*4,max_reads=220).source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert lift_current_interval_set(b,**args,depths=((3,3),)*4).status=='stale_or_unqualified_residual'

def test_missing_candidate_remainder_full_possible():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='normalized_gap',engine='union').proof
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    r=lift_current_interval_set(b,proof=cal,query=x[0],candidates=y[:4],query_group=18,depths=((8,8),)*4)
    assert r.status=='unresolved_candidate_inventory' and r.possible==tuple(v.anchor for v in y[:4]) and not r.guaranteed_numeric_inclusion
    with pytest.raises(ValueError):lift_current_interval_set(b,proof=cal,query=x[0],candidates=y[:4],query_group=9,depths=((8,8),)*4)
