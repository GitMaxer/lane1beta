from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_progressive_directed import rank_current_progressive_directed
from .round_progressive_directed import replay_rounds

def test_actual_current_progressive_rank_cold_and_source_counters():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.01,)).proof
    exact=rank_current_contrastive(b,proof=m,query=x[0],candidates=y[:4])
    args=dict(proof=m,query=x[0],candidates=y[:4],budget_bits=2*4*2*8)
    r=rank_current_progressive_directed(b,**args)
    assert r.status=='numeric_progressive_ranking_only' and r.source_calls==77==exact.source_calls and r.source_bytes==exact.source_bytes
    assert all(v.lower<=a.distance<=v.upper for v,a in zip(r.rows,exact.rows))
    assert r.numeric_winner is None or r.numeric_winner==exact.numeric_order[0]
    depth,codes,rounds=replay_rounds(r.refinement_records,4,2);assert tuple(map(tuple,depth))==tuple(z.depths for z in r.rows)
    assert rank_current_progressive_directed(KnowledgeBody.loads(raw),**args)==r and b.dumps()==raw and not r.factual_match_verified
    assert rank_current_progressive_directed(b,**args,max_reads=76).source_calls==0

def test_absent_candidate_is_retained_and_never_certified():
    b,s,F,C,x,y,p=fixture();raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.01,)).proof
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    r=rank_current_progressive_directed(b,proof=m,query=x[0],candidates=y[:4],budget_bits=2*4*2*8)
    assert r.status=='partial_numeric_progressive_ranking_only' and r.numeric_winner is None
    assert r.rows[0].lower is None and r.rows[0].known_facets==() and y[0].anchor in r.possible and y[0].anchor not in r.numeric_inventory
