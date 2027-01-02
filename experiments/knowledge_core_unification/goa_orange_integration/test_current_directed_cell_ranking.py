import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_directed_cell_ranking import rank_current_directed_cells

def test_actual_current_cell_score_intervals_and_exact_readback():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.01,)).proof
    exact=rank_current_contrastive(b,proof=m,query=x[0],candidates=y[:4])
    args=dict(proof=m,query=x[0],candidates=y[:4],depths=((8,8),)*4)
    a=rank_current_directed_cells(b,**args);r=rank_current_directed_cells(b,**args,engine='rational')
    assert a.status=='numeric_cell_ranking_only' and a.source_calls==77 and a.logical_cell_bits==128 and a.exact_local_scores==0
    for z,v,w in zip(exact.rows,a.rows,r.rows):
        assert v.lower<=w.lower<=z.distance<=w.upper<=v.upper
    if a.numeric_winner:assert a.numeric_winner==exact.numeric_order[0]
    all_exact=rank_current_directed_cells(b,**args,exact_anchors=tuple(z.anchor for z in y[:4]))
    assert tuple(z.exact_score for z in all_exact.rows)==tuple(z.distance for z in exact.rows)
    assert all_exact.source_calls==exact.source_calls and all_exact.exact_local_scores==4 and not all_exact.factual_match_verified
    assert rank_current_directed_cells(KnowledgeBody.loads(raw),**args)==a and b.dumps()==raw

def test_missing_facet_and_relevant_source_revision():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.01,)).proof
    # Delete one facet from both current witnesses at a held target (actual
    # reported revision, source group still current; HKB remains authority).
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        after=dict(obs['after']);after.pop(s[1].labels[1]);b.write(encode(dict(obs,revision=1,after=after)),expected_prior=0)
    r=rank_current_directed_cells(b,proof=m,query=x[0],candidates=y[:4],depths=((10,10),)*4,exact_anchors=(y[0].anchor,))
    assert r.rows[0].depths==(10,0) and r.rows[0].known_facets==(True,False) and r.rows[0].exact_score is None and r.exact_local_scores==0
    obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='y:a0:0:0')
    b.write(encode(dict(obs,revision=1)),expected_prior=0)
    assert rank_current_directed_cells(b,proof=m,query=x[0],candidates=y[:4],depths=((8,8),)*4).status=='stale_or_unqualified_model'

def test_depth_zero_distinguishes_coarse_observed_from_unknown():
    b,s,F,C,x,y,p=fixture();m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.01,)).proof
    r=rank_current_directed_cells(b,proof=m,query=x[0],candidates=y[:4],depths=((0,0),)*4)
    assert all(v.depths==(0,0) and v.known_facets==(True,True) for v in r.rows)
    raw=b.dumps()
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        after=dict(obs['after']);after.pop(s[1].labels[1]);b.write(encode(dict(obs,revision=1,after=after)),expected_prior=0)
    changed=rank_current_directed_cells(b,proof=m,query=x[0],candidates=y[:4],depths=((0,0),)*4)
    assert changed.rows[0].depths==(0,0) and changed.rows[0].known_facets==(True,False) and changed.binding_sha!=r.binding_sha
