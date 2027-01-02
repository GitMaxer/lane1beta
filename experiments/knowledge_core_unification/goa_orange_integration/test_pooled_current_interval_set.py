from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set
from .current_interval_candidate_set import lift_current_interval_set
from .pooled_current_interval_set import pooled_lift_current_interval_set

def test_pooled_actual_current_exact_parity_saving_and_cold():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.01,)).proof
    c=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union').proof
    args=dict(proof=c,query=x[0],candidates=y[:4],query_group=18,depths=((3,3),)*4)
    baseline=lift_current_interval_set(b,**args)
    result=pooled_lift_current_interval_set(b,**args)
    assert result.engine=='pooled' and result.result.source_calls==149 and baseline.source_calls==221
    assert replace(result.result,source_calls=baseline.source_calls,source_bytes=baseline.source_bytes)==baseline
    assert pooled_lift_current_interval_set(KnowledgeBody.loads(raw),**args,max_reads=149)==result and b.dumps()==raw
    assert pooled_lift_current_interval_set(b,**args,max_reads=148).result.source_calls==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a9:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert pooled_lift_current_interval_set(b,**args).result.status=='stale_or_unqualified_residual'

def test_pooled_partial_target_and_exact_numeric_readback():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='gap',engine='union').proof
    args=dict(proof=cal,query=x[0],candidates=y[:4],query_group=18,depths=((0,0),)*4,exact_anchors=tuple(v.anchor for v in y[:4]))
    old=lift_current_interval_set(b,**args);new=pooled_lift_current_interval_set(b,**args).result
    assert replace(new,source_calls=old.source_calls,source_bytes=old.source_bytes)==old and new.exact_numeric_set
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    old=lift_current_interval_set(b,**args);new=pooled_lift_current_interval_set(b,**args).result
    assert replace(new,source_calls=old.source_calls,source_bytes=old.source_bytes)==old and new.status=='unresolved_candidate_inventory'
