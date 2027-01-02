from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_observed_ball_atlas import setup
from .current_phase_image import PhaseBasis
from .current_phase_ranking import observed_phase_ranking,verify_observed_phase_rank

def test_actual_ranking_is_current_not_inferred_partial_score():
    b,z,r=setup();ns=b._owner.namespace;raw=b.dumps()
    a=PhaseBasis(np.tile([.3,.1,0.,0.],(32,1)),np.zeros(32))
    kw=dict(namespace=ns,spec=z,query=r[0],candidates=r[4:],basis=a,depths=(3,3),k=1)
    x=observed_phase_ranking(b,**kw)
    assert x.source_calls==3 and x.rows[0].actual_depths==(0,3) and x.rows[0].exact_score is None and x.rows[1].exact_score==1.
    assert not x.execution_permitted and b.dumps()==raw and x.model_sha
    assert verify_observed_phase_rank(KnowledgeBody.loads(raw),receipt=x,**kw)==x
    assert verify_observed_phase_rank(b,receipt=replace(x,exact_topk=(0,)),**kw)is None or x.exact_topk==(0,)
    strict=observed_phase_ranking(b,**kw,missing='refuse')
    assert strict.status=='unqualified_candidate_scope' and not strict.possible
    cap=observed_phase_ranking(b,**kw,max_exact_rows=0)
    assert cap.exact_score_evals==0 and not cap.exact_topk
    assert observed_phase_ranking(b,**kw,max_reads=2).source_calls==0
    obs=next(o for op,o in decode(raw)['actions']if op=='write'and o['left']=='src:partial')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    fresh=observed_phase_ranking(b,**kw)
    assert fresh.rows[0].cell_packet==x.rows[0].cell_packet and fresh.model_sha!=x.model_sha
    assert verify_observed_phase_rank(b,receipt=x,**kw)is None

def test_full_current_exact_topk_no_partial():
    b,z,r=setup();ns=b._owner.namespace;a=PhaseBasis(np.tile([.3,.1,0.,0.],(32,1)),np.zeros(32))
    x=observed_phase_ranking(b,namespace=ns,spec=z,query=r[0],candidates=(r[1],r[2],r[5]),basis=a,depths=(2,2),k=1)
    assert x.status=='exact_current_topk' and x.exact_topk==(2,) and x.rows[2].exact_score==1.
